#!/usr/bin/env bash
# Record the exact environment for reproducibility (writes logs/env.txt).
set -euo pipefail
mkdir -p logs
{
  echo "# environment recorded $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  python -V
  python -c "import platform; print('platform:', platform.platform())"
  python -c "import torch; print('torch:', torch.__version__, '| cuda available:', torch.cuda.is_available())"
  python - <<'EOF'
import importlib.metadata as m
names = ["numpy","pandas","scipy","librosa","soundfile","matplotlib",
         "scikit-learn","torch","torchaudio","PyYAML","torch-vggish-yamnet"]
for n in names:
    try:
        print(n + "==" + m.version(n))
    except m.PackageNotFoundError:
        print(n + "== (not installed)")
EOF
} > logs/env.txt
echo "written logs/env.txt"
