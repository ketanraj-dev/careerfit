from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from docx import Document
from pypdf import PdfWriter

from careerfit.features import fit_vectorizer, pair_features
from careerfit.monitor import FEATURES, calculate_drift
from careerfit.parsing import MAX_BYTES, parse_resume
from careerfit.skills import extract_skills, skill_gap


def test_skill_aliases_and_boundaries():
    skills=extract_skills("JavaScript, Python, sklearn, K8s, continuous integration and C++")
    assert {"JavaScript","Python","Scikit-learn","Kubernetes","CI/CD","C++"} <= set(skills)
    assert "Java" not in skills
    assert "SQL" not in extract_skills("NoSQL")


def test_gap_empty_dictionary_is_unknown_not_zero():
    assert skill_gap("Python", "A friendly person")['coverage'] is None


def test_gap_has_auditable_difference():
    gap=skill_gap("Python SQL Docker", "Python SQL Kubernetes AWS")
    assert gap['matched_skills']==['Python','SQL']
    assert gap['missing_skills']==['AWS','Kubernetes']
    assert gap['coverage']==0.5


def test_tfidf_unseen_text_cannot_extend_vocabulary():
    vectorizer=fit_vectorizer(["python python engineer", "python engineer"],["sql engineer", "sql python engineer"])
    assert 'engineer' in vectorizer.vocabulary_
    x=pair_features(['unseentesttoken python'],['engineer sql'],vectorizer)
    assert 'unseentesttoken' not in vectorizer.vocabulary_
    assert x.shape==(1,5)
    assert np.isfinite(x).all()


@pytest.mark.parametrize('name,content',[("resume.exe",b'a'*80),("resume.txt",b''),("resume.txt",b'a'*(MAX_BYTES+1)),("resume.txt",b'\xff\xfe'),("resume.pdf",b'not a pdf')])
def test_parser_rejects_unsupported_or_invalid_files(name,content):
    with pytest.raises(ValueError): parse_resume(name,content)


def test_parser_utf8():
    text="Python developer with extensive SQL experience and several projects."
    assert parse_resume('resume.txt',text.encode())==text


def test_parser_reads_docx_tables():
    doc=Document()
    doc.add_paragraph("Experienced Python developer with software engineering projects.")
    doc.add_table(rows=1,cols=1).cell(0,0).text="Docker Kubernetes SQL"
    buffer=BytesIO();doc.save(buffer)
    assert "Kubernetes" in parse_resume('resume.docx',buffer.getvalue())


def test_parser_explains_scanned_pdf_limit():
    writer=PdfWriter();writer.add_blank_page(width=600,height=800)
    buffer=BytesIO();writer.write(buffer)
    with pytest.raises(ValueError,match='OCR'):parse_resume('scan.pdf',buffer.getvalue())


def test_parser_rejects_encrypted_pdf():
    writer=PdfWriter();writer.add_blank_page(width=600,height=800);writer.encrypt('password')
    buffer=BytesIO();writer.write(buffer)
    with pytest.raises(ValueError,match='Password'):parse_resume('locked.pdf',buffer.getvalue())


def test_drift_requires_minimum_sample_size():
    ref={k:list(range(100)) for k in FEATURES}
    cur={k:[0]*5 for k in FEATURES}
    assert calculate_drift(ref,cur)['status']=='insufficient_data'


def test_drift_stable_and_shifted():
    ref={k:list(range(100)) for k in FEATURES}
    assert calculate_drift(ref,ref)['status']=='stable'
    shifted={k:[1000]*80 for k in FEATURES}
    assert calculate_drift(ref,shifted)['status']=='drift_detected'
    assert all(f['drift'] for f in calculate_drift(ref,shifted)['features'])


def test_split_never_leaks_resume_groups(tmp_path,monkeypatch):
    import careerfit.data as data
    monkeypatch.setattr(data,'DATA',tmp_path)
    raw=tmp_path/'raw';raw.mkdir()
    rows=[{'resume_text':f'Candidate group {g} has Python SQL machine learning experience. '+ 'Project engineering teamwork. '*5,
           'job_description_text':f'Role category {label}: Seeking Python SQL software engineering skills. '+ 'Responsibilities and qualifications. '*5,
           'label':label} for g in range(30) for label in ('No Fit','Potential Fit','Good Fit')]
    rows.append(dict(rows[0]))
    pd.DataFrame(rows[:60]).to_csv(raw/'train.csv',index=False)
    pd.DataFrame(rows[60:]).to_csv(raw/'test.csv',index=False)
    stats=data.prepare()
    assert stats['usable_rows']==90
    frames=[pd.read_json(tmp_path/'processed'/f'{s}.jsonl',lines=True) for s in ('train','validation','test')]
    groups=[set(f.resume_group) for f in frames]
    assert not groups[0]&groups[1] and not groups[0]&groups[2] and not groups[1]&groups[2]
    assert sum(len(f) for f in frames)==90


def test_redaction_removes_common_contact_details():
    from careerfit.data import redact
    value=redact('Email person@example.com, call +91 98765 43210, https://example.com/profile. Python SQL')
    assert 'person@example.com' not in value and '98765' not in value and 'https://' not in value
    assert 'Python SQL' in value
