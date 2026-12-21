import Foundation

package enum JSONNumber {
    case boolean(Bool)
    case integer(Int)
    case floating(Double)

    package init(_ number: NSNumber) {
        if CFGetTypeID(number) == CFBooleanGetTypeID() {
            self = .boolean(number.boolValue)
            return
        }
        let integer: Int?
        if number is NSDecimalNumber {
            integer = Int(number.stringValue)
        } else if CFNumberIsFloatType(number) {
            integer = Int(exactly: number.doubleValue)
        } else {
            integer = Int(exactly: number)
        }
        self = integer.map(Self.integer) ?? .floating(number.doubleValue)
    }
}
