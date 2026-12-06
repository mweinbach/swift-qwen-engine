# Run from a release build on Windows ARM64. The engine checks token IDs
# on every repeat and returns a nonzero exit code on any parity failure.
[CmdletBinding()]
param(
    [ValidateSet('peak', 'copy', 'math', 'code', 'prose', 'long', 'batch')]
    [string[]] $Cases = @('peak', 'copy', 'math', 'code', 'prose', 'long', 'batch'),
    [ValidateRange(1, 1000)]
    [int] $Repeat = 4,
    [switch] $CheckReference,
    [switch] $FullDraft
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$engine = Join-Path $repo '.build/release/qwen-engine.exe'
if (!(Test-Path -LiteralPath $engine)) {
    throw 'Build the engine with swift build -c release --product qwen-engine first.'
}

$days = foreach ($i in 0..127) {
    "On day $($i + 1), the library checked out $(140 + $i % 20) books and received $(120 + $i % 9) returns."
}
$prompts = @{
    # Intentionally repetitive. The target still verifies each proposal.
    peak = 'Output the word ping exactly 300 times, separated by a single space. No introduction, numbering, punctuation, or newlines. Begin with ping.'
    # A small document edit with long unchanged spans and different end points.
    copy = (@('In the report below, replace North with South in the heading and Provisional with Final on the last line. Keep all other text and line breaks unchanged. Return only the revised report.', '', 'North branch circulation') + $days[0..7] + 'Provisional') -join "`n"
    math = 'Janet''s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers'' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers'' market?'
    code = 'Write a Swift function that merges two sorted arrays of integers in linear time. Include an example and explain the complexity.'
    prose = 'Explain how a database''s write-ahead log helps recovery after a power failure. Include a short example and distinguish durability from isolation.'
    long = ($days + "Describe trends in the library's daily checkout and return data in two sentences.") -join "`n"
}

function Invoke-Measurement([string] $Case, [int] $Runs) {
    $command = if ($Case -eq 'batch') { 'bench-batch' } else { 'bench' }
    # One prefill token plus 32 complete eight-position blocks for the peak test.
    $limit = if ($Case -in 'peak', 'copy') { 257 } elseif ($Case -in 'batch', 'long') { 96 } else { 192 }
    $effort = if ($Case -in 'peak', 'copy') { 'off' } else { 'high' }
    $options = @($command, '--max-seq-len', 8192, '--effort', $effort, '--max-tokens', $limit, '--repeat', $Runs)
    if ($Case -ne 'batch') { $options += @('--prompt', $prompts[$Case]) }
    $log = @(& $engine @options)
    $log | Out-Host
    if ($LASTEXITCODE) { throw "Benchmark failed for $Case (exit $LASTEXITCODE)" }
    if ($Case -eq 'peak' -and !($log -match '^\[DFlash2 peak\] [\d.]+ tok/s theoretical')) {
        throw 'DFlash2 peak could not be calculated. Check the drafter and device bandwidth.'
    }
    $groups = if ($Case -eq 'batch') { 3 } else { 1 }
    $tokens = @($log -match '^  Token digests? ')
    if ($tokens.Count -ne $groups * $Runs) { throw "Missing token digests for $Case" }
    if ($Runs -gt 1) {
        $labels = if ($Case -eq 'batch') { 'B=1', 'B=4', 'B=8' } else { 'AR', 'DFlash2' }
        $rates = @($log | ForEach-Object {
            if ($_ -match 'Measured ([\d.]+) tok/s') {
                [double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture)
            }
        })
        if ($rates.Count -eq $labels.Count * $Runs) {
            for ($j = 0; $j -lt $labels.Count; $j++) {
                $warm = @(1..($Runs - 1) | ForEach-Object { $rates[$_ * $labels.Count + $j] } | Sort-Object)
                $mid = [math]::Floor($warm.Count / 2)
                $median = ($warm[$mid] + $warm[$warm.Count - 1 - $mid]) / 2
                Write-Host ("{0} {1}    first {2:F1}    warm median {3:F1} tok/s" -f $Case, $labels[$j], $rates[$j], $median)
            }
        }
    }
    # Repeats already compare every ID inside the process.
    return ($tokens[0..($groups - 1)] -join '|')
}

$previousLookup = $env:QWEN_PROMPT_LOOKUP
Push-Location -LiteralPath $repo
try {
    if ($FullDraft) { $env:QWEN_PROMPT_LOOKUP = '0' }
    foreach ($case in $Cases) {
        Write-Host "`n=== $case ==="
        $result = Invoke-Measurement $case $Repeat
        if ($CheckReference) {
            $previousPack = $env:QWEN_PACK_BF16
            $previousScales = $env:QWEN_PACK_EXPERT_SCALES
            $previousGain = $env:QWEN_DRAFT_GAIN
            $runLookup = $env:QWEN_PROMPT_LOOKUP
            try {
                $env:QWEN_PACK_BF16 = '0'
                $env:QWEN_PACK_EXPERT_SCALES = '0'
                $env:QWEN_DRAFT_GAIN = '0'
                $env:QWEN_PROMPT_LOOKUP = '0'
                $reference = Invoke-Measurement $case 1
                if ($result -cne $reference) { throw "Full-weight token digest mismatch for $case" }
                Write-Host "Full-weight token digests match for $case."
            } finally {
                $env:QWEN_PACK_BF16 = $previousPack
                $env:QWEN_PACK_EXPERT_SCALES = $previousScales
                $env:QWEN_DRAFT_GAIN = $previousGain
                $env:QWEN_PROMPT_LOOKUP = $runLookup
            }
        }
    }
} finally {
    $env:QWEN_PROMPT_LOOKUP = $previousLookup
    Pop-Location
}
