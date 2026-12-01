"""Auditable dictionary extraction; mentions are evidence, not proof of mastery."""
import re

ALIASES = {
    "Python": ["python"], "Java": ["java"], "JavaScript": ["javascript", "java script"],
    "TypeScript": ["typescript"], "C++": ["c++"], "C#": ["c#", "c sharp"], "R": ["r programming", "r language"],
    "SQL": ["sql", "structured query language"], "HTML": ["html", "html5"], "CSS": ["css", "css3"],
    "React": ["react", "reactjs", "react.js"], "Angular": ["angular", "angularjs"], "Vue": ["vue", "vuejs"],
    "Node.js": ["node.js", "nodejs"], "Django": ["django"], "Flask": ["flask"], "FastAPI": ["fastapi"],
    "Spring": ["spring boot", "spring framework"], ".NET": [".net", "asp.net"], "PHP": ["php"], "Ruby": ["ruby"],
    "Go": ["golang", "go language"], "Rust": ["rust"], "Swift": ["swift"], "Kotlin": ["kotlin"],
    "Machine Learning": ["machine learning", "ml models"], "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"], "Computer Vision": ["computer vision"],
    "TensorFlow": ["tensorflow"], "PyTorch": ["pytorch"], "Scikit-learn": ["scikit-learn", "sklearn"],
    "Pandas": ["pandas"], "NumPy": ["numpy"], "Statistics": ["statistics", "statistical analysis"],
    "Data Analysis": ["data analysis", "data analytics"], "Data Engineering": ["data engineering"],
    "Data Visualization": ["data visualization", "data visualisation"], "Tableau": ["tableau"], "Power BI": ["power bi", "powerbi"],
    "Excel": ["excel", "spreadsheets"], "Spark": ["spark", "pyspark"], "Hadoop": ["hadoop"],
    "Kafka": ["kafka"], "Airflow": ["airflow"], "ETL": ["etl", "extract transform load"],
    "AWS": ["aws", "amazon web services"], "Azure": ["azure"], "GCP": ["gcp", "google cloud"],
    "Docker": ["docker", "containerization", "containerisation"], "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"], "Linux": ["linux", "unix"], "Git": ["git", "github", "gitlab"],
    "CI/CD": ["ci/cd", "continuous integration", "continuous delivery", "continuous deployment"],
    "MLOps": ["mlops", "ml ops"], "MLflow": ["mlflow"], "REST APIs": ["rest api", "restful", "rest services"],
    "Microservices": ["microservices", "micro-services"], "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"], "MongoDB": ["mongodb"], "Redis": ["redis"], "NoSQL": ["nosql"],
    "Testing": ["unit testing", "pytest", "test automation", "automated testing"], "Agile": ["agile", "scrum"],
    "Communication": ["communication", "communicate effectively"], "Leadership": ["leadership", "team leadership"],
    "Teamwork": ["teamwork", "team work", "cross-functional", "collaboration"],
    "Problem Solving": ["problem solving", "problem-solving"], "Project Management": ["project management"],
    "Customer Service": ["customer service", "customer support"], "Sales": ["sales"],
    "Marketing": ["marketing"], "SEO": ["seo", "search engine optimization"],
    "Accounting": ["accounting"], "Financial Analysis": ["financial analysis"], "Budgeting": ["budgeting", "budget management"],
    "Recruitment": ["recruitment", "recruiting", "talent acquisition"], "Human Resources": ["human resources", "hr management"],
    "Cybersecurity": ["cybersecurity", "cyber security", "information security"],
    "Networking": ["networking", "network administration"], "AutoCAD": ["autocad"],
    "Electrical Engineering": ["electrical engineering"], "Mechanical Engineering": ["mechanical engineering"],
    "Quality Assurance": ["quality assurance", "quality control"], "Supply Chain": ["supply chain"],
    "Healthcare": ["healthcare", "health care"], "Nursing": ["nursing"], "Research": ["research"]
}
PATTERNS = {skill: re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(a) for a in aliases) + r")(?![a-z0-9])", re.I)
            for skill, aliases in ALIASES.items()}


def extract_skills(text: str) -> list[str]:
    return sorted(skill for skill, pattern in PATTERNS.items() if pattern.search(text))


def skill_gap(resume: str, job: str) -> dict:
    resume_skills, job_skills = set(extract_skills(resume)), set(extract_skills(job))
    matched, missing = sorted(resume_skills & job_skills), sorted(job_skills - resume_skills)
    return {"resume_skills": sorted(resume_skills), "job_skills": sorted(job_skills), "matched_skills": matched,
            "missing_skills": missing, "coverage": len(matched)/len(job_skills) if job_skills else None,
            "recommendations": [f"If you have {skill} experience, add a specific project or outcome to your resume; otherwise practise it in a small project." for skill in missing[:6]],
            "note": "Dictionary-based text mentions. Missing means not detected in the resume, not that the candidate lacks the skill. Job mentions may include optional skills."}
