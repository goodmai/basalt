#!/bin/bash
# Security audit for Basalt: source greps, repository hygiene and an OSV scan of every
# pinned dependency in Package.resolved.
#
# Usage:
#   ./scripts/security_audit.sh                        full audit; exit 1 on any failed check
#   ./scripts/security_audit.sh --osv-only [RESOLVED]  only the OSV scan (default Package.resolved)

set -eo pipefail

# Query OSV for every pin in $1 (Package.resolved).
#
# OSV's SwiftPM ecosystem is "SwiftURL", and it keys packages by their repository URL
# without the scheme — "github.com/apple/swift-nio", not "swift-nio". Asking for the bare
# name matches nothing: every query comes back {} and the scan passes by never checking
# anything. For the same reason a query that fails (network, HTTP error, unparsable reply)
# fails the scan instead of counting as "no vulnerabilities".
#
# Returns 1 when a dependency is affected or could not be checked, so CI stops rather than
# filing it in a report nobody reads.
osv_scan() {
    python3 -u "$(dirname "${BASH_SOURCE[0]}")/security_osv.py" "${1:-Package.resolved}"
}

if [[ "${1:-}" == "--osv-only" ]]; then
    osv_scan "${2:-Package.resolved}"
    exit $?
fi

echo "🔒 Basalt Security Audit"
echo "=============================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color
# Plain text when not on a terminal (CI logs, tee into the report).
[ -t 1 ] || { RED=''; GREEN=''; YELLOW=''; NC=''; }

ISSUES_FOUND=0

# 1. Check for hardcoded secrets
echo "1️⃣  Checking for hardcoded secrets..."
# Look for credential *values*, not identifiers containing "token": the old
# pattern matched every `case maxTokens = "max_tokens"` in a CodingKeys enum and
# so failed on every run, which is the fastest way to teach people to ignore a
# security check. Two things are worth flagging — a literal that looks like a
# real key, and a credential-ish name assigned a long literal (never a `case`,
# which is JSON field mapping).
CRED_VALUE='sk-ant-[A-Za-z0-9_-]{20}|sk-[A-Za-z0-9]{32}|gh[pousr]_[A-Za-z0-9]{30}|github_pat_[A-Za-z0-9_]{30}|hf_[A-Za-z0-9]{30}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{20}|-----BEGIN (RSA|OPENSSH|EC|PRIVATE) PRIVATE KEY'
CRED_ASSIGN='(let|var)[[:space:]]+[A-Za-z_]*([Pp]assword|[Ss]ecret|[Aa]pi[Kk]ey|[Aa]uth[Tt]oken)[A-Za-z_]*[[:space:]]*(:[^=]*)?=[[:space:]]*"[^"]{12,}"'

if git grep -IqE "$CRED_VALUE" -- . ||
   grep -rInE "$CRED_ASSIGN" Sources/ --include="*.swift" | grep -v "^[^:]*:[0-9]*: *case " >/dev/null; then
    echo -e "${RED}❌ FAIL: Potential hardcoded secrets found${NC}"
    ISSUES_FOUND=$((ISSUES_FOUND + 1))
else
    echo -e "${GREEN}✅ PASS: No hardcoded secrets detected${NC}"
fi
# A redaction placeholder in a tracked file means a tool rewrote a credential reference
# while editing it; the v0.3.0 release push broke on exactly that in release.yml.
PLACEHOLDER='<''REDACTED>'
if git grep -qIF "$PLACEHOLDER" -- . ':!scripts/security_audit.sh' 2>/dev/null; then
    echo -e "${RED}❌ FAIL: redaction placeholder in a tracked file (a credential reference was overwritten)${NC}"
    ISSUES_FOUND=$((ISSUES_FOUND + 1))
fi
echo ""

# 2. Check for SQL injection vulnerabilities
echo "2️⃣  Checking for SQL injection vulnerabilities..."
if grep -r "SELECT.*\\$\|INSERT.*\\$\|UPDATE.*\\$\|DELETE.*\\$" Sources/ --include="*.swift" | grep -v "//" >/dev/null; then
    echo -e "${RED}❌ FAIL: Potential SQL injection via string interpolation${NC}"
    ISSUES_FOUND=$((ISSUES_FOUND + 1))
else
    echo -e "${GREEN}✅ PASS: No SQL string interpolation found${NC}"
fi
echo ""

# 3. Check for unsafe force unwraps in production code
echo "3️⃣  Checking for force unwraps (!)..."
FORCE_UNWRAPS=$({ grep -r "!" Sources/ --include="*.swift" | grep -v "// " | grep -v "!=" | grep -v "try!" || true; } | wc -l)
if [ "$FORCE_UNWRAPS" -gt 20 ]; then
    echo -e "${YELLOW}⚠️  WARNING: Found $FORCE_UNWRAPS potential force unwraps${NC}"
    echo "   (Review manually - some may be safe)"
else
    echo -e "${GREEN}✅ PASS: Minimal force unwraps ($FORCE_UNWRAPS)${NC}"
fi
echo ""

# 4. Dependency vulnerability scan (OSV)
echo "4️⃣  Running dependency vulnerability scan (OSV)..."
if osv_scan Package.resolved; then
    echo -e "${GREEN}✅ PASS: No known vulnerabilities in pinned dependencies${NC}"
else
    echo -e "${RED}❌ FAIL: OSV scan found affected or unchecked dependencies${NC}"
    ISSUES_FOUND=$((ISSUES_FOUND + 1))
fi
echo ""

# 5. Check for print/dump statements (information leakage)
echo "5️⃣  Checking for debug print statements..."
DEBUG_PRINTS=$({ grep -r "print(\|dump(\|debugPrint(" Sources/ --include="*.swift" | grep -v "// " || true; } | wc -l)
if [ "$DEBUG_PRINTS" -gt 5 ]; then
    echo -e "${YELLOW}⚠️  WARNING: Found $DEBUG_PRINTS print/dump statements${NC}"
    echo "   (Keep credentials and raw sessions out of all diagnostics)"
else
    echo -e "${GREEN}✅ PASS: Minimal print statements ($DEBUG_PRINTS)${NC}"
fi
echo ""

# 6. Check for weak cryptography
echo "6️⃣  Checking for weak cryptography..."
if grep -rE 'MD5|SHA1|RC4|DES($|[^C]|C[[:alnum:]_])' Sources/ --include="*.swift" | grep -v "// " | grep -v "^Sources/BasaltCore/HubTransfer.swift:.*\(gitBlobSHA1\|Insecure\.SHA1()\)" >/dev/null; then
    echo -e "${RED}❌ FAIL: Weak cryptographic algorithms detected${NC}"
    ISSUES_FOUND=$((ISSUES_FOUND + 1))
else
    echo -e "${GREEN}✅ PASS: No weak crypto algorithms found${NC}"
fi
echo ""

# 7. Check for HTTP (non-HTTPS) URLs
echo "7️⃣  Checking for HTTP (insecure) URLs..."
if grep -r "http://" Sources/ --include="*.swift" | grep -v "// " | grep -v "localhost\|127.0.0.1" >/dev/null; then
    echo -e "${YELLOW}⚠️  WARNING: HTTP URLs found (should use HTTPS)${NC}"
else
    echo -e "${GREEN}✅ PASS: No insecure HTTP URLs found${NC}"
fi
echo ""

# 8. Check for environment variable exposure
echo "8️⃣  Checking .env files are in .gitignore..."
if grep -q "\.env" .gitignore; then
    echo -e "${GREEN}✅ PASS: .env files in .gitignore${NC}"
else
    echo -e "${RED}❌ FAIL: .env files not in .gitignore${NC}"
    ISSUES_FOUND=$((ISSUES_FOUND + 1))
fi
echo ""

# 9. Check for sensitive files in git
echo "9️⃣  Checking for sensitive files in repository..."
SENSITIVE_FILES=$(git ls-files | grep -E "\.key$|\.pem$|\.p12$|credentials|secret" || true)
if [ -n "$SENSITIVE_FILES" ]; then
    echo -e "${RED}❌ FAIL: Sensitive files found in repository${NC}"
    ISSUES_FOUND=$((ISSUES_FOUND + 1))
else
    echo -e "${GREEN}✅ PASS: No sensitive files in repository${NC}"
fi
echo ""

# 10. Swift Package dependency check
echo "🔟 Checking Swift Package dependencies..."
if [ -f "Package.resolved" ]; then
    DEPS_COUNT=$(grep -c "identity" Package.resolved || true)
    echo -e "${GREEN}✅ Found $DEPS_COUNT dependencies in Package.resolved${NC}"
    # Per-dependency versions are listed by the OSV scan above.
else
    echo -e "${YELLOW}⚠️  WARNING: Package.resolved not found${NC}"
fi
echo ""

# 11. GitHub Actions third-party action pinning
echo "1️⃣1️⃣ Checking third-party GitHub Actions are pinned to full commit SHAs..."
UNPINNED_ACTIONS=$(grep -En 'uses:[[:space:]]+[^.].*@v[0-9]' .github/workflows/*.yml .github/actions/*/action.yml 2>/dev/null || true)
if [ -n "$UNPINNED_ACTIONS" ]; then
    echo -e "${RED}❌ FAIL: Unpinned third-party actions found (must use 40-character commit SHAs)${NC}"
    ISSUES_FOUND=$((ISSUES_FOUND + 1))
else
    echo -e "${GREEN}✅ PASS: All third-party GitHub Actions pinned to full commit SHAs${NC}"
fi
echo ""

# Summary
echo "=============================="
echo "📊 Audit Summary"
echo "=============================="
if [ $ISSUES_FOUND -eq 0 ]; then
    echo -e "${GREEN}✅ PASS: All security checks passed!${NC}"
    echo ""
    echo "Security score: 11/11 🏆"
    exit 0
else
    echo -e "${RED}❌ FAIL: $ISSUES_FOUND security issues found${NC}"
    echo ""
    echo "Please fix the issues above before deploying to production."
    exit 1
fi
