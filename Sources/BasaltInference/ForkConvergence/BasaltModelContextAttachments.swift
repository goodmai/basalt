import Foundation
import MLXLMCommon

struct BasaltModelContextAttachments {
    var mtpDrafter: (any MTPDrafterModel)?
    var batch: BatchCore?
    var ringSession: DistributedRingSession?

    init(
        mtpDrafter: (any MTPDrafterModel)? = nil,
        batch: BatchCore? = nil,
        ringSession: DistributedRingSession? = nil
    ) {
        self.mtpDrafter = mtpDrafter
        self.batch = batch
        self.ringSession = ringSession
    }

    var isEmpty: Bool {
        mtpDrafter == nil && batch == nil && ringSession == nil
    }
}

enum BasaltModelContextSeam {
    static let attachmentsUserInfoKey = "basalt.attachments"

    static func attachments(in context: ModelContext) -> BasaltModelContextAttachments {
        context.userInfo[attachmentsUserInfoKey] as? BasaltModelContextAttachments ?? BasaltModelContextAttachments()
    }

    static func setAttachments(_ attachments: BasaltModelContextAttachments, on context: inout ModelContext) {
        if attachments.isEmpty {
            context.userInfo.removeValue(forKey: attachmentsUserInfoKey)
        } else {
            context.userInfo[attachmentsUserInfoKey] = attachments
        }
    }
}

struct BasaltRuntimeContext {
    var modelContext: ModelContext
    var attachments: BasaltModelContextAttachments
    var forwardProbe: (any ForwardProbe)?

    init(
        modelContext: ModelContext,
        attachments: BasaltModelContextAttachments? = nil,
        forwardProbe: (any ForwardProbe)? = nil
    ) {
        self.modelContext = modelContext
        self.attachments = attachments ?? BasaltModelContextSeam.attachments(in: modelContext)
        self.forwardProbe = forwardProbe ?? modelContext.probe
    }
}

extension ModelContext {
    var mtpDrafter: (any MTPDrafterModel)? {
        get { BasaltModelContextSeam.attachments(in: self).mtpDrafter }
        set {
            var current = BasaltModelContextSeam.attachments(in: self)
            current.mtpDrafter = newValue
            BasaltModelContextSeam.setAttachments(current, on: &self)
        }
    }

    var batch: BatchCore? {
        get { BasaltModelContextSeam.attachments(in: self).batch }
        set {
            var current = BasaltModelContextSeam.attachments(in: self)
            current.batch = newValue
            BasaltModelContextSeam.setAttachments(current, on: &self)
        }
    }

    var ringSession: DistributedRingSession? {
        get { BasaltModelContextSeam.attachments(in: self).ringSession }
        set {
            var current = BasaltModelContextSeam.attachments(in: self)
            current.ringSession = newValue
            BasaltModelContextSeam.setAttachments(current, on: &self)
        }
    }
}
