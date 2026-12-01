"""Create a portable source and document archive without source resume datasets."""
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output'
OUT.mkdir(exist_ok=True)
archive=OUT/'CareerFit_AI_CIE3_Submission.zip'
allowed=['careerfit','tests','docs','samples','.github']
root_files=['README.md','pyproject.toml','requirements-lock.txt','Dockerfile','compose.yaml','Makefile','start.command','.gitignore','.dockerignore']
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for name in root_files:
        p=ROOT/name
        if p.exists():z.write(p,'CareerFit_AI/'+name)
    for folder in allowed:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':
                z.write(p,'CareerFit_AI/'+str(p.relative_to(ROOT)))
    z.write(Path(__file__),'CareerFit_AI/scripts/package_submission.py')
    for p in OUT.iterdir():
        if p.is_file() and p.suffix in ('.docx','.pdf','.pptx'):
            z.write(p,'CareerFit_AI/submission_documents/'+p.name)
    for p in (OUT/'evidence').glob('*'):
        if p.is_file() and p.suffix in ('.json','.txt','.xml','.png'):
            z.write(p,'CareerFit_AI/evidence/'+p.name)
    for name in ('source_manifest.json','data_profile.json'):
        p=ROOT/'data'/name
        if p.exists():z.write(p,'CareerFit_AI/data/'+name)
print(f'Created {archive} ({archive.stat().st_size/1024/1024:.1f} MB).')
print('Raw/processed resumes, extracted job texts, environments, tracking databases and trained model weights are excluded. Run the documented pipeline after extraction.')
