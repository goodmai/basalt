import BasaltCore
import Foundation

extension MCPToolCatalog {
    static let weightVizDescriptors: [MCPToolDescriptor] = [
        MCPToolDescriptor(
            name: "xray_loss_landscape",
            description: "Experiment: sample a 2D random-direction parameter loss landscape surface and optional merge tree around active weights. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "tensorName": ["type": "string", "description": "Optional target weight tensor name"],
                "gridSize": ["type": "integer", "minimum": 3, "maximum": 31, "description": "Grid side length (default 11)"],
                "radius": ["type": "number", "description": "Perturbation radius in (0, 5.0] (default 0.25)"],
                "seed": ["type": "integer", "minimum": 0, "description": "PRNG seed (default 42)"],
                "includeMergeTree": ["type": "boolean", "description": "Include topological merge tree barriers (default true)"],
            ])
        ),
        MCPToolDescriptor(
            name: "xray_tda_mapper",
            description: "Experiment: compute topological TDA Mapper graph and persistent H0/H1 barcodes across model representations. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "layerIndex": ["type": "integer", "minimum": 0, "description": "Optional transformer layer index"],
                "kNeighbors": ["type": "integer", "minimum": 2, "maximum": 32, "description": "k-NN graph degree (default 6)"],
                "resolution": ["type": "integer", "minimum": 2, "maximum": 16, "description": "Cover interval count (default 6)"],
                "gain": ["type": "number", "description": "Cover overlap fraction in [0.05, 0.95] (default 0.3)"],
                "sampleLimit": ["type": "integer", "minimum": 8, "maximum": 512, "description": "Sample vector cap (default 128)"],
            ])
        ),
        MCPToolDescriptor(
            name: "xray_rmt_spectrum",
            description: "Experiment: analyze Heavy-Tailed Self-Regularization (HTSR) power-law and Marchenko-Pastur eigenvalue spectra. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "layerIndices": ["type": "array", "items": ["type": "integer"], "description": "Optional list of layer indices"],
                "includePerExpert": ["type": "boolean", "description": "Include per-expert breakdown for MoE layers (default true)"],
                "maxLayers": ["type": "integer", "minimum": 1, "description": "Maximum layers to analyze (default 12)"],
            ])
        ),
        MCPToolDescriptor(
            name: "xray_trajectory_3d",
            description: "Experiment: embed layer/unit trajectories in 3D via mphate, pca3d, randproj3d, or tsne3d. Requires serve --research-tools.",
            inputSchema: ResearchTool.object([
                "checkpoints": ["type": "array", "description": "Optional explicit checkpoint matrix"],
                "layerIndex": ["type": "integer", "minimum": 0, "description": "Optional target layer index"],
                "method": [
                    "type": "string",
                    "enum": TrajectoryEmbeddingMethod.allCases.map(\.rawValue),
                    "description": "Projection method (default mphate)",
                ],
                "kNeighbors": ["type": "integer", "minimum": 1, "description": "Neighborhood size (default 5)"],
                "epochLabels": ["type": "array", "items": ["type": "integer"], "description": "Optional epoch indices"],
            ])
        ),
    ]
}
