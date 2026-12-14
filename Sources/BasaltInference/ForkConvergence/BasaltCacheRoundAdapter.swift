import Foundation
import MLXLMCommon

package final class BasaltCacheRoundAdapter {
    private let storage: KVCacheStorage
    private var openRound: KVCacheRound?

    package init?(_ cache: [KVCache], maximumPositions: Int) {
        let storage = KVCacheStorage(cache)
        guard let round = storage.beginRound(maximumPositions: maximumPositions) else {
            return nil
        }
        self.storage = storage
        self.openRound = round
    }

    package var isRoundOpen: Bool {
        storage.roundIsOpen && openRound != nil
    }

    package var processedTokenCount: Int {
        storage.processedTokenCount
    }

    package var caches: [KVCache] {
        openRound?.caches ?? storage.cache
    }

    @discardableResult
    package func commit(retaining: Int) -> Int {
        guard let round = openRound else { return 0 }
        openRound = nil
        return storage.commit(round, retaining: retaining).committedPositions
    }

    @discardableResult
    package func rollback() -> Int {
        guard let round = openRound else { return 0 }
        openRound = nil
        return storage.rollback(round).discardedPositions
    }

    package static func canStageRounds(_ cache: [KVCache], maximumPositions: Int) -> Bool {
        guard let adapter = BasaltCacheRoundAdapter(cache, maximumPositions: maximumPositions) else {
            return false
        }
        adapter.rollback()
        return true
    }
}
