import BasaltCore
import Foundation
import MLX

private enum GyroTrellisMSL {
    static let lutI8Header: String = {
        let lut = GGUFDequant.gyroTrellisLUTI8
        var words: [String] = []
        words.reserveCapacity(1024)
        for i in stride(from: 0, to: 4096, by: 4) {
            let b0 = UInt32(UInt8(bitPattern: lut[i]))
            let b1 = UInt32(UInt8(bitPattern: lut[i + 1])) << 8
            let b2 = UInt32(UInt8(bitPattern: lut[i + 2])) << 16
            let b3 = UInt32(UInt8(bitPattern: lut[i + 3])) << 24
            words.append(String(format: "0x%08xu", b0 | b1 | b2 | b3))
        }
        return "constant uint tq_lut_i8_u[1024] = {\(words.joined(separator: ","))};\n"
    }()

    static let lutF16Header: String = {
        let words = GGUFDequant.gyroTrellisLUTU32.map { String(format: "0x%08xu", $0) }
        return "constant uint tq_lut_f16_u[2048] = {\(words.joined(separator: ","))};\n"
    }()

    static let commonHelpers = """
        #include <metal_math>
        #include <metal_simdgroup>
        inline float gyro_rdh(device const uchar* b) {
            return float(as_type<half>(ushort(uint(b[0]) | (uint(b[1]) << 8u))));
        }

        template <int KB>
        inline void gyro_tq_states(device const uchar* b, int ui, thread uint* s) {
            device const ushort* qs16 = (device const ushort*)(b + 2);
            if (KB == 8) {
                const uint w01 = qs16[2 * ui];
                const uint w23 = qs16[2 * ui + 1];
                const uint prev = b[2 + ((4 * ui + 31) & 31)];
                const uint b0 = w01 & 0xFFu;
                const uint b1 = w01 >> 8u;
                const uint b2 = w23 & 0xFFu;
                const uint b3 = w23 >> 8u;
                s[0] = (prev << 8u) | b0;
                s[1] = (b0 << 8u) | b1;
                s[2] = (b1 << 8u) | b2;
                s[3] = (b2 << 8u) | b3;
                return;
            }
            constexpr int NW = 2 * KB;
            const int off3 = (28 - 4 * ui) * KB;
            const int wb = off3 >> 4;
            const int r = off3 & 15;
            const int wi1 = wb + 1 >= NW ? wb + 1 - NW : wb + 1;
            const int wi2 = wb + 2 >= NW ? wb + 2 - NW : wb + 2;
            const int wi3 = wb + 3 >= NW ? wb + 3 - NW : wb + 3;
            const ulong v = ulong(qs16[wb])
                | (ulong(qs16[wi1]) << 16u)
                | (ulong(qs16[wi2]) << 32u)
                | (ulong(qs16[wi3]) << 48u);
            for (int i = 0; i < 4; ++i) {
                s[i] = uint(v >> uint(r + (3 - i) * KB)) & 0xFFFFu;
            }
        }

        template <int KB>
        inline void gyro_tqp_states(device const uchar* b, int ui, thread uint* s) {
            device const ushort* qs16 = (device const ushort*)(b + 2);
            constexpr int NW = 4 * KB;
            const int s0 = (56 - 8 * ui) * KB;
            const int wb = s0 >> 4;
            const int r = s0 & 15;
            const int wi1 = wb + 1 >= NW ? wb + 1 - NW : wb + 1;
            const int wi2 = wb + 2 >= NW ? wb + 2 - NW : wb + 2;
            const int wi3 = wb + 3 >= NW ? wb + 3 - NW : wb + 3;
            ulong v = ulong(qs16[wb])
                | (ulong(qs16[wi1]) << 16u)
                | (ulong(qs16[wi2]) << 32u)
                | (ulong(qs16[wi3]) << 48u);
            v >>= uint(r);
            if (8 + 7 * KB + 15 > 64 && r != 0) {
                const int wi4 = wb + 4 >= NW ? wb + 4 - NW : wb + 4;
                v |= ulong(qs16[wi4]) << uint(64 - r);
            }
            for (int j = 0; j < 8; ++j) {
                s[j] = uint(v >> uint((7 - j) * KB)) & 0x7FFFu;
            }
        }
        """

    static let matmulHeader = BasaltMetalSubstrate.wave2Header + "\n" + lutI8Header + commonHelpers + """
        template <int KB, bool IS_PAIR>
        inline float gyro_unit_dot_i8(
            device const uchar* blk,
            device const float* x_blk,
            int ui,
            float i8_scale,
            threadgroup const char* tg_lut
        ) {
            const float d = gyro_rdh(blk) * i8_scale;
            float unit_sum = 0.0f;
            if (!IS_PAIR) {
                uint st[4];
                gyro_tq_states<KB>(blk, ui, st);
                for (int i = 0; i < 4; ++i) {
                    const uint x = (st[i] & 0x7FFFu) * 0x9E3779B1u;
                    const uint pa = x >> 21u;
                    const uint pb = (x >> 10u) & 2047u;
                    const int col = ui * 16 + i * 4;
                    unit_sum += float(tg_lut[2u * pa]) * x_blk[col]
                        + float(tg_lut[2u * pa + 1u]) * x_blk[col + 1]
                        + float(tg_lut[2u * pb]) * x_blk[col + 2]
                        + float(tg_lut[2u * pb + 1u]) * x_blk[col + 3];
                }
            } else {
                uint st[8];
                gyro_tqp_states<KB>(blk, ui, st);
                for (int j = 0; j < 8; ++j) {
                    const uint p = (st[j] * 0x9E3779B1u) >> 21u;
                    const int col = ui * 16 + j * 2;
                    unit_sum += float(tg_lut[2u * p]) * x_blk[col]
                        + float(tg_lut[2u * p + 1u]) * x_blk[col + 1];
                }
            }
            return d * unit_sum;
        }
        """

    static let matmulSource = """
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup uchar tg_lut_bytes[4096];
        for (uint i = tid; i < 1024u; i += 128u) {
            ((threadgroup uint*)tg_lut_bytes)[i] = tq_lut_i8_u[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const char* tg_lut = (threadgroup const char*)tg_lut_bytes;

        const uint row_in_sg = lane >> 3u;
        const int ui = int(lane & 7u);
        const uint row = (uint(threadgroup_position_in_grid.x) * 4u + sg) * 4u + row_in_sg;
        const uint tok = uint(threadgroup_position_in_grid.y);
        if (row >= uint(N)) { return; }

        const int n_blk = K / 128;
        device const uchar* w_row = weights + ulong(row) * ulong(n_blk) * ulong(BB);
        device const float* x_row = x + ulong(tok) * ulong(K);
        float acc = 0.0f;
        for (int b = 0; b < n_blk; ++b) {
            acc += gyro_unit_dot_i8<KB, IS_PAIR>(w_row + ulong(b) * ulong(BB), x_row + ulong(b) * 128ul, ui, 3.984375f / 127.0f, tg_lut);
        }
        const float sum = basalt_det_lane_sum<8>(acc);
        if ((lane & 7u) == 0u) {
            out[ulong(tok) * ulong(N) + ulong(row)] = static_cast<OutT>(sum);
        }
        """

    static let dequantSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint row = uint(threadgroup_position_in_grid.x) * 4u + sg;
        if (row >= uint(N)) { return; }

        const int n_blk = K / 128;
        const int ui = int(lane & 7u);
        const int blk_stride = 4;
        device const uchar* w_row = weights + ulong(row) * ulong(n_blk) * ulong(BB);
        device OutT* out_row = out + ulong(row) * ulong(K);
        for (int b = int(lane >> 3u); b < n_blk; b += blk_stride) {
            device const uchar* blk = w_row + ulong(b) * ulong(BB);
            const float d = gyro_rdh(blk);
            if (!IS_PAIR) {
                uint st[4];
                gyro_tq_states<KB>(blk, ui, st);
                for (int i = 0; i < 4; ++i) {
                    const uint x = (st[i] & 0x7FFFu) * 0x9E3779B1u;
                    const float2 a = float2(as_type<half2>(tq_lut_f16_u[x >> 21u]));
                    const float2 c = float2(as_type<half2>(tq_lut_f16_u[(x >> 10u) & 2047u]));
                    const ulong col = ulong(b) * 128ul + ulong(ui * 16 + i * 4);
                    out_row[col] = static_cast<OutT>(a.x * d);
                    out_row[col + 1ul] = static_cast<OutT>(a.y * d);
                    out_row[col + 2ul] = static_cast<OutT>(c.x * d);
                    out_row[col + 3ul] = static_cast<OutT>(c.y * d);
                }
            } else {
                uint st[8];
                gyro_tqp_states<KB>(blk, ui, st);
                for (int j = 0; j < 8; ++j) {
                    const uint p = (st[j] * 0x9E3779B1u) >> 21u;
                    const float2 a = float2(as_type<half2>(tq_lut_f16_u[p]));
                    const ulong col = ulong(b) * 128ul + ulong(ui * 16 + j * 2);
                    out_row[col] = static_cast<OutT>(a.x * d);
                    out_row[col + 1ul] = static_cast<OutT>(a.y * d);
                }
            }
        }
        """
}

extension TrellisSRAMMetalKernels {
    private static let gyroMatmulKernel = MLXFast.metalKernel(
        name: "basalt_gyro_trellis_matmul_i8",
        inputNames: ["x", "weights"],
        outputNames: ["out"],
        source: GyroTrellisMSL.matmulSource,
        header: GyroTrellisMSL.matmulHeader,
        ensureRowContiguous: true
    )

    private static let gyroDequantKernel = MLXFast.metalKernel(
        name: "basalt_gyro_trellis_dequant",
        inputNames: ["weights"],
        outputNames: ["out"],
        source: GyroTrellisMSL.dequantSource,
        header: GyroTrellisMSL.lutF16Header + GyroTrellisMSL.commonHelpers,
        ensureRowContiguous: true
    )

    package static func gyroDequantize(
        weights: MLXArray,
        type: GGUFGyroTrellisType,
        rows: Int,
        columns: Int,
        dtype: DType = .float32,
        useMetal: Bool = true
    ) -> MLXArray {
        precondition(rows > 0 && columns > 0 && columns.isMultiple(of: 128))
        let outType = supportedDTypes.contains(dtype) ? dtype : .float32
        guard useMetal, Device.defaultDevice() == .gpu, weights.dtype == .uint8 else {
            return cpuGyroDequantize(weights: weights, type: type, rows: rows, columns: columns, dtype: outType)
        }
        let groups = (rows + 3) / 4
        let out = gyroDequantKernel(
            [contiguous(weights.reshaped(-1))],
            template: [
                ("OutT", outType),
                ("N", rows),
                ("K", columns),
                ("BB", type.block.bytes),
                ("KB", type.kBits),
                ("IS_PAIR", type.isPairTrellis),
            ],
            grid: (groups * 128, 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, columns]],
            outputDTypes: [outType]
        )[0]
        return out.dtype == dtype ? out : out.asType(dtype)
    }

    package struct GyroMatmulOptions {
        package var signs: MLXArray?
        package var applyHadamard: Bool
        package var useMetal: Bool

        package init(signs: MLXArray? = nil, applyHadamard: Bool = false, useMetal: Bool = true) {
            self.signs = signs
            self.applyHadamard = applyHadamard
            self.useMetal = useMetal
        }
    }

    package static func gyroMatmul(
        _ x: MLXArray,
        weights: MLXArray,
        type: GGUFGyroTrellisType,
        rows: Int,
        columns: Int,
        options: GyroMatmulOptions = .init()
    ) -> MLXArray {
        precondition(rows > 0 && columns > 0 && columns.isMultiple(of: 128) && x.dim(-1) == columns)
        let leading = Array(x.shape.dropLast())
        let tokens = max(1, x.size / columns)
        let outType = supportedDTypes.contains(x.dtype) ? x.dtype : .float32
        let xPrepared = prepareGyroActivations(
            x, columns: columns, signs: options.signs, applyHadamard: options.applyHadamard, useMetal: options.useMetal
        )
        guard options.useMetal, Device.defaultDevice() == .gpu, weights.dtype == .uint8 else {
            return cpuGyroMatmul(xPrepared, weights: weights, type: type, rows: rows, columns: columns, outType: x.dtype)
        }
        let groups = (rows + 15) / 16
        let out = gyroMatmulKernel(
            [contiguous(xPrepared.reshaped(tokens, columns)), contiguous(weights.reshaped(-1))],
            template: [
                ("OutT", outType),
                ("N", rows),
                ("K", columns),
                ("BB", type.block.bytes),
                ("KB", type.kBits),
                ("IS_PAIR", type.isPairTrellis),
            ],
            grid: (groups * 128, tokens, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[tokens, rows]],
            outputDTypes: [outType]
        )[0]
        return (out.dtype == x.dtype ? out : out.asType(x.dtype)).reshaped(leading + [rows])
    }

    private static func prepareGyroActivations(
        _ x: MLXArray,
        columns: Int,
        signs: MLXArray?,
        applyHadamard: Bool,
        useMetal: Bool
    ) -> MLXArray {
        var xF32 = x.asType(.float32)
        if let signs {
            xF32 = xF32 * signs.asType(.float32).reshaped(1, columns)
        }
        return applyHadamard ? BasaltMetalSubstrate.fwht128(xF32, useMetal: useMetal) : xF32
    }

    private static func cpuGyroDequantize(
        weights: MLXArray,
        type: GGUFGyroTrellisType,
        rows: Int,
        columns: Int,
        dtype: DType
    ) -> MLXArray {
        let raw = contiguous(weights.asType(.uint8))
        eval(raw)
        let bytes = raw.asArray(UInt8.self)
        let floats = GGUFDequant.floats(bytes.span.bytes, gyroTrellis: type, count: rows * columns)
        return MLXArray(floats, [rows, columns]).asType(dtype)
    }

    private static func cpuGyroMatmul(
        _ xF32: MLXArray,
        weights: MLXArray,
        type: GGUFGyroTrellisType,
        rows: Int,
        columns: Int,
        outType: DType
    ) -> MLXArray {
        let w = cpuGyroDequantize(weights: weights, type: type, rows: rows, columns: columns, dtype: .float32)
        let leading = Array(xF32.shape.dropLast())
        let tokens = max(1, xF32.size / columns)
        let y = matmul(xF32.reshaped(tokens, columns), w.T).reshaped(leading + [rows])
        return y.dtype == outType ? y : y.asType(outType)
    }
}
