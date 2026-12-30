import Foundation
import MLXLMCommon

extension D4S4HessianEncoder {
    package static let defaultCalibrationCorpus: String = calibrationParagraphs.joined(separator: "\n\n")

    package static func effectiveCalibrationSamples(batches: [[Int32]]) -> Int {
        var total = 0
        var unique: Set<Int32> = []
        for batch in batches {
            total += batch.count
            unique.formUnion(batch)
        }
        guard total > 0 else { return 0 }
        return min(total, max(1, unique.count) * 2)
    }

    private static let calibrationParagraphs: [String] = [
        "In computer architecture, memory bandwidth often limits the throughput of autoregressive language models during single-token generation because every weight matrix must be streamed from unified memory into the compute units once per output token.",
        "Photosynthesis converts solar radiation into chemical energy inside chloroplasts, where light-dependent reactions split water molecules to release oxygen and synthesize ATP and NADPH for the Calvin cycle.",
        "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) >> 1\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    res, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            res.append(left[i]); i += 1\n        else:\n            res.append(right[j]); j += 1\n    return res + left[i:] + right[j:]",
        "The Mediterranean basin experienced dramatic shifts in maritime trade routes during the Bronze Age, connecting Mycenaean palatial economies with Levantine ports, Egyptian grain surpluses, and Anatolian copper mines.",
        "Let A be a symmetric positive definite matrix of dimension n. Its Cholesky factorization A = L L^T exists uniquely with positive diagonal entries and requires approximately n^3 / 3 floating point operations.",
        "SELECT department, COUNT(*) AS headcount, AVG(salary) AS mean_pay FROM employees WHERE hire_date >= '2022-01-01' GROUP BY department HAVING COUNT(*) > 5 ORDER BY mean_pay DESC;",
        "During winter storms over the North Atlantic, baroclinic instability converts available potential energy from meridional temperature gradients into synoptic-scale cyclones with steep pressure troughs.",
        "A balanced binary search tree maintains logarithmic height O(log n) under insertions and deletions by applying local rotations whenever a subtree violates its height or color invariant.",
        "Question: What is the boiling point of water at standard atmospheric pressure? Answer: Water boils at 100 degrees Celsius or 212 degrees Fahrenheit at sea level pressure of 101.325 kilopascals.",
        "In corporate finance, net present value discounts future cash flows by the weighted average cost of capital, enabling analysts to compare multi-year projects with differing risk profiles and horizons.",
        "The violin belongs to the string family and produces sound when horsehair coated with rosin draws across four tuned strings, exciting resonant modes in the spruce top plate and maple back.",
        "struct RingBuffer<Element> {\n    private var storage: [Element?]\n    private var head = 0\n    private var count = 0\n    mutating func push(_ value: Element) -> Bool {\n        guard count < storage.count else { return false }\n        storage[(head + count) % storage.count] = value\n        count += 1\n        return true\n    }\n}",
        "Organic chemists distinguish stereoisomers into enantiomers, which are non-superimposable mirror images with identical boiling points, and diastereomers, which exhibit distinct physical properties and reactivity.",
        "Urban transit planners evaluate rail corridors using catchment radius, headway reliability, transfer penalties, and peak load factors rather than measuring average vehicle speed in isolation.",
        "When debugging a race condition in concurrent code, verify which thread owns each mutable structure, remove ad-hoc sleeps, and construct deterministic stress tests that exercise concurrent readers and writers.",
        "In probability theory, Chebyshev's inequality bounds the tail probability P(|X - mu| >= k * sigma) <= 1 / k^2 for any random variable with finite variance, regardless of distributional symmetry.",
        "{\"service\":\"inventory\",\"region\":\"eu-central-1\",\"replicas\":4,\"limits\":{\"cpu_millis\":2000,\"memory_mb\":4096},\"healthy\":true,\"endpoints\":[\"/health\",\"/metrics\",\"/v1/items\"]}",
        "Plate tectonics explains earthquakes and volcanic arcs through the motion of rigid lithospheric slabs over the ductile asthenosphere, with oceanic crust subducting beneath less dense continental margins.",
        "To compute the greatest common divisor of two positive integers a and b, repeatedly replace (a, b) with (b, a mod b) until b reaches zero; the remaining value of a is the gcd.",
        "Summary of quarterly logistics: air freight transit times improved by 14 percent across Pacific lanes, while port congestion delayed container clearance by 3.2 days on average.",
        "Classical thermodynamics defines entropy change dS = dQ_rev / T for reversible processes and establishes that no cyclic heat engine can exceed Carnot efficiency 1 - T_cold / T_hot.",
        "In distributed consensus protocols such as Raft, each server operates as leader, follower, or candidate; a leader appends entries to its log and commits once a majority of nodes acknowledge durability.",
        "Bread fermentation relies on Saccharomyces cerevisiae metabolizing maltose and glucose into carbon dioxide and ethanol, while glutenin and gliadin hydrate to form an elastic protein network.",
        "The human visual cortex processes edges and spatial frequencies in V1 before routing motion cues along the dorsal stream and object identity features along the ventral stream toward inferotemporal areas.",
        "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')): continue\n        for v, w in graph[u]:\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd; heapq.heappush(pq, (nd, v))\n    return dist",
        "Quantum harmonic oscillators possess discrete energy levels E_n = hbar * omega * (n + 1/2), demonstrating non-zero ground-state energy mandated by the Heisenberg uncertainty principle.",
        "International aviation uses Coordinated Universal Time and standardized phonetic alphabets to prevent ambiguity across air traffic control sectors during approach, departure, and holding patterns.",
        "In macroeconomics, central banks adjust short-term policy rates and open-market asset purchases to steer inflation expectations toward target while avoiding destabilizing contractions in employment.",
        "A hash table resolves collisions either through separate chaining with linked buckets or open addressing with linear, quadratic, or double-hashing probe sequences kept below a load factor threshold.",
        "Botanists classify gymnosperms separately from angiosperms because conifer seeds develop exposed on cone scales instead of enclosed within an ovary that matures into a protective fruit.",
        "When designing a REST API, keep GET idempotent and cacheable, validate request payloads before mutating state, return structured error codes with clear messages, and enforce strict bounds on pagination.",
        "In algebraic topology, the fundamental group captures equivalence classes of loops based at a point under continuous deformation, distinguishing a torus from a sphere even though both are compact surfaces.",
        "Hydraulic engineers compute head loss along circular pipes using the Darcy-Weisbach equation, where friction factor depends on Reynolds number and relative wall roughness across laminar and turbulent regimes.",
        "During medieval European urbanization, craft guilds regulated apprenticeship standards, workshop pricing, and raw material allocation while funding civic infrastructure and mutual aid funds.",
        "A convolutional neural network exploits translation equivariance by sharing small spatial filter kernels across image coordinates, reducing parameter count dramatically compared to fully connected layers.",
        "In marine biology, hydrothermal vents along mid-ocean ridges sustain chemosynthetic ecosystems powered by hydrogen sulfide oxidation rather than sunlight, supporting dense colonies of tube worms.",
        "To reverse a singly linked list in place, maintain previous, current, and next pointers; at each node redirect current.next to previous and advance both pointers until current becomes null.",
        "Seismologists estimate earthquake epicenter distances from the arrival-time difference between faster compressional P-waves and slower transverse S-waves recorded at three or more monitoring stations.",
        "Modern garbage collectors combine generational hypotheses with concurrent mark-sweep or compacting phases so short-lived objects are reclaimed quickly without introducing long application pauses.",
        "In nutrition science, essential amino acids cannot be synthesized endogenously by human metabolism and must be obtained from dietary proteins spanning legumes, grains, dairy, fish, or eggs.",
        "An operational amplifier configured with negative feedback forces its inverting and non-inverting input terminals toward equal voltage, yielding predictable closed-loop gain determined by external resistors.",
        "Glaciologists reconstruct past atmospheric carbon dioxide concentrations by analyzing microscopic air bubbles trapped in deep Antarctic ice cores spanning hundreds of thousands of years.",
        "In functional programming, persistent immutable data structures employ structural sharing across trees so updates allocate only O(log n) new nodes while leaving earlier snapshots safely readable.",
        "Алгоритм быстрой сортировки выбирает опорный элемент и делит массив на две части так, чтобы элементы меньше опорного оказались слева, а большие — справа, обеспечивая среднюю сложность O(n log n).",
        "В квантовой механике уравнение Шрёдингера описывает эволюцию волновой функции во времени, связывая её производную с оператором Гамильтона для заданной потенциальной энергии системы.",
        "La fotosíntesis transforma la energía luminosa en enlaces químicos estables dentro de los cloroplastos vegetales, liberando oxígeno molecular a partir de la fotólisis del agua.",
        "En teoría de grafos, el algoritmo de Kruskal construye un árbol de expansión mínima ordenando las aristas por peso ascendente y uniéndolas mediante una estructura de conjuntos disjuntos.",
        "Le théorème de Bayes relie la probabilité conditionnelle d'une hypothèse après observation à sa probabilité a priori et à la vraisemblance des données mesurées en laboratoire.",
        "In der numerischen linearen Algebra vermeidet die QR-Zerlegung mit Householder-Spiegelungen die Quadrierung der Konditionszahl, die bei der Lösung normaler Gleichungen auftritt.",
        "fn binary_search(nums: &[i32], target: i32) -> Option<usize> {\n    let (mut lo, mut hi) = (0, nums.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if nums[mid] < target { lo = mid + 1; } else { hi = mid; }\n    }\n    (lo < nums.len() && nums[lo] == target).then_some(lo)\n}",
        "A relational database uses write-ahead logging so committed transactions survive sudden power loss; dirty pages are flushed asynchronously after their redo records reach durable storage.",
        "In signal processing, the fast Fourier transform factors a discrete transform of length N into recursively smaller transforms, lowering arithmetic cost from quadratic to O(N log N).",
        "Meteorologists distinguish between radiative fog formed during calm clear nights over cooling ground and advection fog generated when warm humid air glides across a colder ocean current.",
        "Для проверки связности неориентированного графа достаточно выполнить поиск в глубину или ширину из произвольной вершины и убедиться, что все остальные вершины были посещены.",
        "El principio de Arquímedes establece que todo cuerpo sumergido total o parcialmente en un fluido experimenta un empuje vertical hacia arriba igual al peso del volumen de fluido desalojado.",
        "When profiling GPU compute kernels, compare achieved memory bandwidth against theoretical DRAM throughput before attempting instruction-level micro-optimizations that do not reduce traffic.",
        "In organic synthesis, protecting groups temporarily mask reactive functional moieties such as alcohols or amines so subsequent reagents modify only the intended carbon skeleton.",
        "Public-key cryptography separates encryption and decryption keys using computationally hard number-theoretic problems such as elliptic curve discrete logarithms or lattice shortest vectors.",
        "CREATE TABLE orders (id BIGINT PRIMARY KEY, customer_id BIGINT NOT NULL, total_cents INT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);\nCREATE INDEX idx_orders_customer ON orders(customer_id, created_at DESC);",
        "During stellar evolution, main-sequence stars fuse hydrogen into helium inside their cores until central fuel depletion triggers core contraction and red-giant envelope expansion.",
        "В сетевых протоколах механизм управления перегрузкой TCP плавно увеличивает окно передачи при подтверждении пакетов и резко снижает скорость при обнаружении потерь.",
        "Los compiladores modernos construyen una representación intermedia en forma de asignación única estática para simplificar la eliminación de código muerto y el análisis de propagación de constantes.",
        "In Bayesian statistics, conjugate priors yield closed-form posterior distributions belonging to the same parametric family, accelerating sequential updates as new observations arrive.",
        "Acoustic waveguides confine sound propagation along rigid channels where transverse boundary conditions discretize allowed modes above specific cutoff frequencies.",
        "func levenshtein(_ a: [Character], _ b: [Character]) -> Int {\n    var prev = Array(0 ... b.count)\n    for (i, ca) in a.enumerated() {\n        var cur = [i + 1] + Array(repeating: 0, count: b.count)\n        for (j, cb) in b.enumerated() {\n            cur[j + 1] = ca == cb ? prev[j] : 1 + min(prev[j], prev[j + 1], cur[j])\n        }\n        prev = cur\n    }\n    return prev[b.count]\n}",
        "Cellular respiration oxidizes pyruvate through the citric acid cycle in the mitochondrial matrix, generating NADH and FADH2 that drive proton pumping across the inner membrane.",
        "In control theory, a proportional-integral-derivative controller combines present error, accumulated past error, and predicted rate of change to stabilize feedback loops without steady-state offset.",
        "Экономисты анализируют эластичность спроса по цене, чтобы оценить, насколько изменится объём продаж при корректировке тарифов на коммунальные услуги или транспорт.",
        "En arquitectura naval, la estabilidad transversal de un buque depende de la altura metacéntrica, que mide la distancia entre el centro de gravedad y el metacentro inicial.",
        "YAML and JSON configuration files should validate schema types, numeric bounds, and required fields before initializing worker pools or binding listening network sockets.",
        "In differential geometry, Gaussian curvature is an intrinsic invariant of a surface that depends solely on distances measured within the surface rather than its ambient embedding.",
        "Electric power grids balance generation and demand continuously near 50 or 60 hertz using spinning reserves, automatic generation control, and battery energy storage inverters.",
        "В кристаллографии дифракция рентгеновских лучей подчиняется закону Вульфа — Брэгга: конструктивная интерференция возникает при разности хода, кратной длине волны излучения.",
        "La estadística no paramétrica ofrece pruebas de rangos como Mann-Whitney y Kruskal-Wallis que no requieren normalidad estricta en muestras pequeñas o con colas pesadas.",
        "Modern filesystems employ copy-on-write B-trees to provide instant snapshots, end-to-end data checksums, and atomic metadata updates without requiring lengthy offline journal replay.",
        "In linguistics, agglutinative languages assemble grammatical markers by concatenating transparent affixes onto a root stem, whereas fusional languages pack multiple features into a single morpheme.",
        "A Bloom filter tests set membership using k independent hash functions over a compact bit array, guaranteeing zero false negatives at the cost of a tunable false-positive probability.",
        "Marine currents transport thermal energy from equatorial oceans toward polar latitudes, moderating coastal climates and supplying nutrient-rich upwelling zones along western continental margins.",
        "In compiler code generation, graph-coloring register allocators construct an interference graph of live variables and spill values to stack slots only when chromatic demand exceeds available registers.",
        "Geothermal power plants extract subterranean heat from volcanic aquifers or engineered dry-rock reservoirs to drive steam turbines with high capacity factors and minimal seasonal variability.",
        "In linear programming, the simplex algorithm traverses vertices along the edges of a convex polytope, improving the objective function at each pivot until optimality or unboundedness is proven.",
        "Астрономы измеряют расстояния до ближайших звёзд методом годичного параллакса, фиксируя видимое смещение звезды на фоне далёких галактик при движении Земли по орбите вокруг Солнца.",
        "En la industria aeroespacial, los materiales compuestos de fibra de carbono ofrecen una elevada relación resistencia-peso que reduce el consumo de combustible durante vuelos transoceánicos.",
        "Event-driven architectures decouple producers from consumers via durable message brokers, allowing independent scaling, replayable audit logs, and graceful backpressure under traffic bursts.",
        "In enzymology, Michaelis-Menten kinetics models reaction velocity v = V_max * [S] / (K_m + [S]), where K_m denotes the substrate concentration achieving half-maximal catalytic rate.",
        "func topologicalSort(edges: [(Int, Int)], nodes: Int) -> [Int] {\n    var adj = Array(repeating: [Int](), count: nodes)\n    var indeg = Array(repeating: 0, count: nodes)\n    for (u, v) in edges { adj[u].append(v); indeg[v] += 1 }\n    var queue = (0 ..< nodes).filter { indeg[$0] == 0 }\n    var order = [Int](); var head = 0\n    while head < queue.count {\n        let u = queue[head]; head += 1; order.append(u)\n        for v in adj[u] { indeg[v] -= 1; if indeg[v] == 0 { queue.append(v) } }\n    }\n    return order\n}",
    ]
}

extension D4S4HessianEncoder {
    package static let defaultCalibrationChatTurns: [(user: String, assistant: String)] = [
        ("Explain why memory bandwidth limits autoregressive language model decoding.", calibrationParagraphs[0]),
        ("How does photosynthesis produce ATP and NADPH?", calibrationParagraphs[1]),
        ("Write a Python implementation of merge sort.", calibrationParagraphs[2]),
        ("Summarize Bronze Age Mediterranean trade networks.", calibrationParagraphs[3]),
        ("State the properties and operation count of Cholesky factorization.", calibrationParagraphs[4]),
        ("Write a SQL query aggregating department headcount and mean pay.", calibrationParagraphs[5]),
        ("Explain baroclinic instability in North Atlantic winter storms.", calibrationParagraphs[6]),
        ("How does a balanced binary search tree maintain O(log n) height?", calibrationParagraphs[7]),
        ("Implement a generic ring buffer in Swift.", calibrationParagraphs[11]),
        ("Write Dijkstra's shortest path algorithm in Python.", calibrationParagraphs[24]),
        ("Implement binary search in Rust.", calibrationParagraphs[49]),
        ("Implement Levenshtein edit distance in Swift.", calibrationParagraphs[64]),
        ("Implement topological sort using Kahn's algorithm in Swift.", calibrationParagraphs[85]),
        ("Объясни принцип работы быстрой сортировки.", calibrationParagraphs[43]),
        ("Explica el algoritmo de Kruskal en teoría de grafos.", calibrationParagraphs[46]),
        ("Explain write-ahead logging in relational databases.", calibrationParagraphs[50]),
    ]

    static func buildDefaultCalibrationTokens(
        using tokenizer: any MLXLMCommon.Tokenizer,
        config: D4S4HessianConfig
    ) -> [Int] {
        let seqLen = max(1, config.calibrationSeqLen)
        let chatBatches = max(1, (max(1, config.calibrationBatches) * 3) / 8)
        let chatBudget = chatBatches * seqLen
        var chatTokens: [Int] = []
        chatTokens.reserveCapacity(chatBudget)
        for turn in defaultCalibrationChatTurns where chatTokens.count < chatBudget {
            let messages: [[String: any Sendable]] = [
                ["role": "user", "content": turn.user],
                ["role": "assistant", "content": turn.assistant],
            ]
            if let ids = try? tokenizer.applyChatTemplate(
                messages: messages, tools: nil, additionalContext: ["enable_thinking": false]
            ), !ids.isEmpty {
                chatTokens.append(contentsOf: ids)
            } else if let ids = try? tokenizer.applyChatTemplate(
                messages: messages, tools: nil, additionalContext: nil
            ), !ids.isEmpty {
                chatTokens.append(contentsOf: ids)
            } else {
                break
            }
        }
        let alignedChat = (min(chatTokens.count, chatBudget) / seqLen) * seqLen
        let rawTokens = tokenizer.encode(text: defaultCalibrationCorpus, addSpecialTokens: false)
        guard alignedChat > 0 else { return rawTokens }
        return Array(chatTokens.prefix(alignedChat)) + rawTokens
    }
}
