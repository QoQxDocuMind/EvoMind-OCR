# Run locally as the host operator. No network route can change this file.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Pause','Resume','Status')][string]$Action,
    [Parameter(Mandatory)][string]$Root
)
$ErrorActionPreference = 'Stop'
$security = (Resolve-Path -LiteralPath (Join-Path $Root 'security')).Path
$marker = Join-Path $security 'paused'
if ($Action -eq 'Pause') {
    [IO.File]::Open($marker, 'OpenOrCreate', 'Write', 'ReadWrite').Dispose()
} elseif ($Action -eq 'Resume') {
    [IO.File]::Delete($marker)
}
if (Test-Path -LiteralPath $marker) {
    'Paused. Accepted work may finish.'
} else {
    'Resumed. Check /status for availability.'
}
