"""Write an exact local environment snapshot; review before publishing."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
# Freeze may contain local paths or private URLs. Keep this snapshot local until reviewed.
path = root/'requirements-lock.txt'
path.write_text(freeze,encoding='utf-8')
print('Python:',sys.version.split()[0])
print('Environment snapshot:',path)
print('Review for local paths, credentials or private URLs before sharing.')
