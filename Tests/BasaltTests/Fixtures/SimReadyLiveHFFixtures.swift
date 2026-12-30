import CryptoKit
import Foundation

enum LiveDishwasherFixtures {
    static let assetPath = "appliance_dishwasher_a01"
    static let thumbnailPNG = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D])

    static let baseUSDA = """
    #usda 1.0
    (
        customLayerData = {
            dictionary SimReady_Metadata = {
                string asset_type = "prop"
                string uuid = "c6c13af3-fa3f-4264-a42f-e1571a7967a3"
                dictionary validation = {
                    dictionary validated_features = {
                        dictionary "2026-02-20" = {
                            dictionary FET001_BASE_NEUTRAL = {
                                string "failing requirements" = "['AA.001']"
                                bool passed = 0
                            }
                        }
                    }
                }
            }
            string asset_name = "appliance_dishwasher_a01"
            string profile = "Prop-Robotics-Neutral"
        }
        defaultPrim = "RootNode"
        metersPerUnit = 1
        subLayers = [
            @./Physics/physics.usda@
        ]
        upAxis = "Z"
    )

    def Xform "RootNode" (
        prepend apiSchemas = ["SemanticsLabelsAPI:wikidata_class", "SemanticsAPI:wikidata_class", "SemanticsLabelsAPI:wikidata_qcode", "SemanticsAPI:wikidata_qcode"]
        kind = "component"
    )
    {
        custom string omni:simready:documentation = "mechanical device for cleaning dishware and cutlery"
        string semantic:wikidata_class:params:semanticData = "dishwasher"
        string semantic:wikidata_class:params:semanticType = "wikidata_class"
        string semantic:wikidata_qcode:params:semanticData = "Q186263"
        string semantic:wikidata_qcode:params:semanticType = "wikidata_qcode"
        token[] semantics:labels:wikidata_class = ["dishwasher"]
        token[] semantics:labels:wikidata_qcode = ["Q186263"]

        def Scope "Materials"
        {
            def Xform "material_helper_xform"
            {
                double3 xformOp:scale = (1, 1, 1)
            }
        }

        def Scope "Geometry"
        {
            def Xform "basket_01_obj_00" (
                prepend apiSchemas = ["MaterialBindingAPI"]
                instanceable = true
                prepend references = @./instances.usda@</Instances/basket_01_mesh_00>
            )
            {
                custom bool _renamed = 1
                custom rel material:binding:physics = </RootNode/PhysicsMaterials/physics_mat_m_opaque__plastic__glossy_white_a01>
                custom double pxr:usd:physics_mass = 1.425005900838311
                quatd xformOp:orient = (1, 0, 0, 0)
                double3 xformOp:scale = (1, 1, 1)
                double3 xformOp:translate = (0.005346327089, 0.1833082587, 0.2416287042)
                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
            }

            def Xform "body_01_obj_00" (
                prepend apiSchemas = ["MaterialBindingAPI"]
                instanceable = true
                prepend references = @./instances.usda@</Instances/body_01_mesh_00>
            )
            {
                custom bool _renamed = 1
                custom rel material:binding:physics = </RootNode/PhysicsMaterials/physics_mat_m_opaque__metal__painted_white_a01>
                custom double pxr:usd:physics_mass = 104.19426746767515
                quatd xformOp:orient = (1, 0, 0, 0)
                double3 xformOp:scale = (1, 1, 1)
                double3 xformOp:translate = (-0.00006687641144, -0.0000335033983, 0.001000016928)
                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
            }

            def Xform "rack_01_obj_00" (
                prepend apiSchemas = ["MaterialBindingAPI"]
                instanceable = true
                prepend references = @./instances.usda@</Instances/rack_01_mesh_00>
            )
            {
                custom bool _renamed = 1
                custom rel material:binding:physics = </RootNode/PhysicsMaterials/physics_mat_m_opaque__plastic__glossy_gray_a01>
                custom double pxr:usd:physics_mass = 8.624048105067589
                quatd xformOp:orient = (1, 0, 0, 0)
                double3 xformOp:scale = (1, 1, 1)
                double3 xformOp:translate = (-0.2149430066, 0.000002195976549, 0.5884840488)
                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
            }

            def Xform "blade_01_obj_00" (
                prepend apiSchemas = ["MaterialBindingAPI"]
                instanceable = true
                prepend references = @./instances.usda@</Instances/blade_01_mesh_00>
            )
            {
                custom bool _renamed = 1
                custom rel material:binding:physics = </RootNode/PhysicsMaterials/physics_mat_m_opaque__plastic__glossy_dark_gray_a01>
                custom double pxr:usd:physics_mass = 0.0952072998901238
                quatd xformOp:orient = (1, 0, 0, 0)
                double3 xformOp:scale = (1, 1, 1)
                double3 xformOp:translate = (-0.003585952101, -0.00003277667565, 0.113695614)
                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
            }

            def Xform "door_01_obj_00" (
                prepend apiSchemas = ["MaterialBindingAPI"]
                instanceable = true
                prepend references = @./instances.usda@</Instances/door_01_mesh_00>
            )
            {
                custom bool _renamed = 1
                custom rel material:binding:physics = </RootNode/PhysicsMaterials/physics_mat_m_opaque__metal__painted_white_a01>
                custom double pxr:usd:physics_mass = 30.26621112318089
                token visibility = "inherited"
                quatd xformOp:orient = (1, 0, 0, 0)
                double3 xformOp:scale = (1, 1, 1)
                double3 xformOp:translate = (0.2692890465, 1.17709984e-8, 0.08455615491)
                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
            }

            def Xform "rack_02_obj_00" (
                instanceable = true
                prepend references = @./instances.usda@</Instances/rack_02_mesh_00>
            )
            {
                custom bool _renamed = 1
                custom double pxr:usd:physics_mass = 8.386268658327893
                quatd xformOp:orient = (1, 0, 0, 0)
                double3 xformOp:scale = (1, 1, 1)
                double3 xformOp:translate = (-0.0075699999, 0.0003850158828, 0.1346757986)
                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
            }
        }

        def Scope "ReferencePrims"
        {
            def Xform "body_01_joint_00" (prepend apiSchemas = ["CollectionAPI:body_01_joint_00"])
            {
                rel collection:body_01_joint_00:includes = </RootNode/Geometry/body_01_obj_00>
                custom double pxr:usd:physics:breakForce = inf
                custom double pxr:usd:physics:breakTorque = inf
                custom string pxr:usd:physics:joint:lowerLimit = "-inf"
                custom string pxr:usd:physics:joint:upperLimit = "inf"
                float3 xformOp:scale = (1, 1, 1)
            }
        }

        def Scope "Grasp"
        {
            def Xform "grasp_identifier"
            {
                uniform token purpose = "guide"
                token visibility = "invisible"
                float3 xformOp:scale = (1, 1, 1)
                double3 xformOp:translate = (0, 0, 0)
            }
        }

        def Scope "PhysicsMaterials"
        {
            def Material "physics_mat_m_opaque__plastic__glossy_white_a01" {}
            def Material "physics_mat_m_opaque__metal__painted_white_a01" {}
            def Material "physics_mat_m_opaque__plastic__glossy_dark_gray_a01" {}
            def Material "physics_mat_m_opaque__plastic__glossy_gray_a01" {}
        }

        def Scope "Joints"
        {
            def Xform "joint_helper_xform" { float3 xformOp:scale = (1, 1, 1) }
        }

        def Scope "VisualMaterials" {}
    }
    """
}

extension LiveDishwasherFixtures {
    static let physicsUSDA = """
    #usda 1.0
    (defaultPrim = "RootNode"; metersPerUnit = 1; upAxis = "Z")

    over "RootNode" (prepend apiSchemas = ["PhysicsArticulationRootAPI"])
    {
        over "Geometry"
        {
            over "basket_01_obj_00" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {}
            over "body_01_obj_00" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) { float physics:mass = 104.19427 }
            over "rack_01_obj_00" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {}
            over "blade_01_obj_00" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {}
            over "door_01_obj_00" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]) { float physics:mass = 30.26621 }
            over "rack_02_obj_00" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {}
        }

        over "PhysicsMaterials"
        {
            over "physics_mat_m_opaque__plastic__glossy_white_a01" (prepend apiSchemas = ["PhysicsMaterialAPI"])
            {
                float physics:dynamicFriction = 0.4
                float physics:restitution = 0.4
                float physics:staticFriction = 0.4
            }
            over "physics_mat_m_opaque__metal__painted_white_a01" (prepend apiSchemas = ["PhysicsMaterialAPI"])
            {
                float physics:dynamicFriction = 0.3
                float physics:restitution = 0.1
                float physics:staticFriction = 0.3
            }
            over "physics_mat_m_opaque__plastic__glossy_dark_gray_a01" (prepend apiSchemas = ["PhysicsMaterialAPI"])
            {
                float physics:dynamicFriction = 0.4
                float physics:restitution = 0.4
                float physics:staticFriction = 0.4
            }
            over "physics_mat_m_opaque__plastic__glossy_gray_a01" (prepend apiSchemas = ["PhysicsMaterialAPI"])
            {
                float physics:dynamicFriction = 0.4
                float physics:restitution = 0.4
                float physics:staticFriction = 0.4
            }
        }

        over "Joints"
        {
            def PhysicsRevoluteJoint "joint_door_01_joint_00" (prepend apiSchemas = ["PhysicsJointStateAPI:angular"])
            {
                uniform token physics:axis = "Y"
                custom rel physics:body0
                prepend rel physics:body0 = </RootNode/Geometry/body_01_obj_00/body_01_mesh_00>
                custom rel physics:body1
                prepend rel physics:body1 = </RootNode/Geometry/door_01_obj_00/door_01_mesh_00>
                float physics:breakForce = inf
                float physics:breakTorque = inf
                point3f physics:localPos0 = (0.26928905, 1.1770998e-8, 0.084556155)
                float physics:lowerLimit = 0
                float physics:upperLimit = 90
            }

            def PhysicsRevoluteJoint "joint_blade_01_joint_00" (prepend apiSchemas = ["PhysicsJointStateAPI:angular"])
            {
                uniform token physics:axis = "Z"
                custom rel physics:body0
                prepend rel physics:body0 = </RootNode/Geometry/body_01_obj_00/body_01_mesh_00>
                custom rel physics:body1
                prepend rel physics:body1 = </RootNode/Geometry/blade_01_obj_00/blade_01_mesh_00>
                float physics:breakForce = inf
                float physics:breakTorque = inf
                point3f physics:localPos0 = (-0.003585952, -0.000032776676, 0.113695614)
                float physics:lowerLimit = -inf
                float physics:upperLimit = inf
            }

            def PhysicsPrismaticJoint "joint_rack_01_joint_00" (prepend apiSchemas = ["PhysicsJointStateAPI:linear"])
            {
                uniform token physics:axis = "X"
                prepend rel physics:body0 = </RootNode/Geometry/body_01_obj_00/body_01_mesh_00>
                prepend rel physics:body1 = </RootNode/Geometry/rack_01_obj_00/rack_01_mesh_00>
                float physics:breakForce = inf
                float physics:breakTorque = inf
                point3f physics:localPos0 = (-0.21487613, 0.000035699373, 0.587484)
                float physics:lowerLimit = 0
                float physics:upperLimit = 0.28963
            }

            def PhysicsPrismaticJoint "joint_rack_02_joint_00" (prepend apiSchemas = ["PhysicsJointStateAPI:linear"])
            {
                uniform token physics:axis = "X"
                prepend rel physics:body0 = </RootNode/Geometry/body_01_obj_00/body_01_mesh_00>
                prepend rel physics:body1 = </RootNode/Geometry/rack_02_obj_00/rack_02_mesh_00>
                float physics:breakForce = inf
                float physics:breakTorque = inf
                point3f physics:localPos0 = (-0.0075031235, 0.00041851928, 0.13367578)
                float physics:lowerLimit = 0
                float physics:upperLimit = 0.35
            }

            def PhysicsFixedJoint "joint_basket_01_joint_00"
            {
                prepend rel physics:body0 = </RootNode/Geometry/rack_02_obj_00/rack_02_mesh_00>
                prepend rel physics:body1 = </RootNode/Geometry/basket_01_obj_00/basket_01_mesh_00>
                float physics:breakForce = inf
                float physics:breakTorque = inf
                point3f physics:localPos0 = (0.012916117, 0.18292324, 0.106952906)
            }
        }
    }
    """

    static let newtonUSDA = """
    #usda 1.0
    (defaultPrim = "RootNode"; doc = "Newton overrides for sm_appliance_dishwasher_a01_01.usd"; metersPerUnit = 1; upAxis = "Z")

    over "RootNode"
    {
        over "Geometry"
        {
            over "body_01_obj_00" (instanceable = true; references = @../instances_newton.usda@</Instances/body_01_mesh_00>) {}
        }

        over "PhysicsMaterials"
        {
            over "physics_mat_m_opaque__plastic__glossy_white_a01" (prepend apiSchemas = ["NewtonMaterialAPI"])
            {
                float newton:rollingFriction = 0.0001
                float newton:torsionalFriction = 0.005
            }
            over "physics_mat_m_opaque__metal__painted_white_a01" (prepend apiSchemas = ["NewtonMaterialAPI"])
            {
                float newton:rollingFriction = 0.0001
                float newton:torsionalFriction = 0.005
            }
        }
    }
    """
}

extension LiveDishwasherFixtures {
    static let charcoalStoveBase = """
    #usda 1.0
    (defaultPrim = "RootNode"; metersPerUnit = 1; upAxis = "Z")
    def Xform "RootNode" {
        token[] semantics:labels:wikidata_class = ["brazier"]
        token[] semantics:labels:wikidata_qcode = ["Q1409660"]
        def Scope "Geometry" {
            def Xform "casserole_01_obj_00" {
                custom double pxr:usd:physics_mass = 24.9
                def Xform "casserole_01_mesh_00" {
                    custom rel material:binding:physics = </RootNode/PhysicsMaterials/cast_iron>
                }
                def Xform "grasp_identifier" {
                    uniform token purpose = "guide"
                    token visibility = "invisible"
                    float3 xformOp:scale = (1, 1, 1)
                }
            }
            def Xform "handle_01_obj_00" {
                custom double pxr:usd:physics_mass = 0.2
                double3 xformOp:scale = (1, 1, 1)
            }
        }
        def Scope "PhysicsMaterials" {
            def Material "cast_iron" {}
            def Material "steel" {}
        }
        def Scope "Joints" {}
    }
    """

    static let charcoalStovePhysics = """
    #usda 1.0
    over "RootNode" {
        over "Geometry" {
            over "handle_01_obj_00" {
                over "handle_01_mesh_00" {
                    float physics:mass = 0.85
                    rel material:binding:physics = </RootNode/PhysicsMaterials/steel>
                }
            }
        }
        over "PhysicsMaterials" {
            over "cast_iron" { float physics:staticFriction = 0.35; float physics:dynamicFriction = 0.3; float physics:restitution = 0.1 }
            over "steel" { float physics:staticFriction = 0.55; float physics:dynamicFriction = 0.45; float physics:restitution = 0.05 }
        }
        over "Joints" {
            def PhysicsRevoluteJoint "handle_hinge" {
                rel physics:body0 = </RootNode/Geometry/casserole_01_obj_00/casserole_01_mesh_00>
                rel physics:body1 = </RootNode/Geometry/handle_01_obj_00/handle_01_mesh_00>
                uniform token physics:axis = "X"
                float physics:lowerLimit = -130
                float physics:upperLimit = 0
            }
        }
    }
    """

    static func sha256Hex(_ data: Data) -> String {
        CryptoKit.SHA256.hash(data: data).map {
            $0 < 16 ? "0" + String($0, radix: 16) : String($0, radix: 16)
        }.joined()
    }

    static func makeBOMData(baseHash: String, physicsHash: String, newtonHash: String, thumbHash: String) -> Data {
        let baseLen = baseUSDA.utf8.count
        let physLen = physicsUSDA.utf8.count
        let newtLen = newtonUSDA.utf8.count
        return Data("""
        {
          "format_version": "1.0",
          "items": [
            {"relative_path": "simready_usd/sm_appliance_dishwasher_a01_01.usd", "size": 21123, "hash": {"sha256": "24e73f18656f56c39ee5f83c065d876dd79392d63c1336c8dc430a0345001cff"}},
            {"relative_path": "simready_usd/.thumbs/256x256/sm_appliance_dishwasher_a01_01.usd.png", "size": \(thumbnailPNG.count), "hash": {"sha256": "\(thumbHash)"}},
            {"relative_path": "simready_usd/.thumbs/256x256/sm_appliance_dishwasher_a01_01.usd_light.png", "size": 280556, "hash": {"sha256": "0dd3fb14ab45fb6d009121fa79c3fec646902862ee89b465ad8b80e1806338db"}},
            {"relative_path": "simready_usd/Textures/.thumbs/256x256/t_metal_chrome_a01_tile_alb.png.png", "size": 91000, "hash": {"sha256": "1111111111111111111111111111111111111111111111111111111111111111"}},
            {"relative_path": "simready_usd/Textures/t_metal_chrome_a01_tile_alb.png", "size": 20673810, "hash": {"sha256": "abd1a44e96a2192d073f407a033346f781ecb4806dbe9bb06786713c37ffbbf7"}},
            {"relative_path": "simready_usd/payloads/base.usda", "size": \(baseLen), "hash": {"sha256": "\(baseHash)"}},
            {"relative_path": "simready_usd/payloads/geometries.usd", "size": 78836162, "hash": {"sha256": "2222222222222222222222222222222222222222222222222222222222222222"}},
            {"relative_path": "simready_usd/payloads/Physics/physics.usda", "size": \(physLen), "hash": {"sha256": "\(physicsHash)"}},
            {"relative_path": "simready_usd/payloads/Newton/enabled.usda", "size": \(newtLen), "hash": {"sha256": "\(newtonHash)"}}
          ]
        }
        """.utf8)
    }

    static func makeLiveRoutes(
        tamperBase: Bool = false,
        tamperBOM: Bool = false,
        badBOMDigestFormat: Bool = false,
        bomFilename: String = "com.nvidia.simready.packaging.bom.json"
    ) -> (routes: [String: Data], bomData: Data, digests: [String: String]) {
        let baseData = Data(baseUSDA.utf8)
        let physicsData = Data(physicsUSDA.utf8)
        let newtonData = Data(newtonUSDA.utf8)
        let baseHash = badBOMDigestFormat ? "not-a-valid-sha256" : sha256Hex(baseData)
        let physicsHash = sha256Hex(physicsData)
        let newtonHash = sha256Hex(newtonData)
        let thumbHash = sha256Hex(thumbnailPNG)
        let bomData = makeBOMData(baseHash: baseHash, physicsHash: physicsHash, newtonHash: newtonHash, thumbHash: thumbHash)
        let expectedBOMHash = sha256Hex(bomData)
        let pkgData = Data("""
        {
          "format_version": "1.0",
          "package_id": "simready.hf.nvidia.simready-assets.appliance_dishwasher_a01.2026.10.08_213707049923",
          "license": "CC-BY-4.0",
          "metadata": [{"name": "\(bomFilename)", "hash": {"sha256": "\(expectedBOMHash)"}}]
        }
        """.utf8)
        let prefix = "https://huggingface.co/datasets/nvidia/simready-assets/resolve/main/\(assetPath)/"
        let routes: [String: Data] = [
            "\(prefix)com.nvidia.simready.packaging.json": pkgData,
            "\(prefix).metadata/\(bomFilename)": tamperBOM ? (bomData + Data(" ".utf8)) : bomData,
            "\(prefix)simready_usd/payloads/base.usda": tamperBase ? (baseData + Data(" ".utf8)) : baseData,
            "\(prefix)simready_usd/payloads/Physics/physics.usda": physicsData,
            "\(prefix)simready_usd/payloads/Newton/enabled.usda": newtonData,
            "\(prefix)simready_usd/.thumbs/256x256/sm_appliance_dishwasher_a01_01.usd.png": thumbnailPNG,
        ]
        let digests: [String: String] = [
            ".metadata/\(bomFilename)": expectedBOMHash,
            "simready_usd/payloads/base.usda": baseHash,
            "simready_usd/payloads/Physics/physics.usda": physicsHash,
            "simready_usd/payloads/Newton/enabled.usda": newtonHash,
            "simready_usd/.thumbs/256x256/sm_appliance_dishwasher_a01_01.usd.png": thumbHash,
        ]
        return (routes, bomData, digests)
    }
}
