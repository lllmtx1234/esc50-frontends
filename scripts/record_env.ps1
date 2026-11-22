# Record the exact environment for reproducibility (writes logs/env.txt).
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
New-Item -ItemType Directory -Force -Path logs | Out-Null
$out = @()
$out += "# environment recorded $(Get-Date -Format o)"
$out += (python -V 2>&1)
$out += (python -c "import platform; print('platform:', platform.platform())" 2>&1)
$out += (python -c "import torch; print('torch:', torch.__version__, '| cuda available:', torch.cuda.is_available())" 2>&1)
$out += (python -c "import importlib.metadata as m; names = ['numpy','pandas','scipy','librosa','soundfile','matplotlib','scikit-learn','torch','torchaudio','PyYAML','torch-vggish-yamnet']; print('\n'.join(n + '==' + m.version(n) for n in names))" 2>&1)
$out | Set-Content -Path logs/env.txt -Encoding UTF8
Write-Host "written logs/env.txt"
