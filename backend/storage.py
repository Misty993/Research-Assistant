"""SQLite 持久化与项目级数据隔离。"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from backend.models import EvidenceClaimInput, ExperimentInput, FeedbackInput, ProjectInput, RecordInput, TaskInput, TrainingPlanInput


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
UPLOAD_DIR = ROOT / "uploads"
DB_PATH = DATA_DIR / "xiaoyan.db"
SESSION_PROJECT_NAME = "__xiaoyan_temporary_session__"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    DATA_DIR.mkdir(exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    UPLOAD_DIR.mkdir(exist_ok=True)
    with connect() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              user_id TEXT NOT NULL,
              name TEXT NOT NULL,
              topic TEXT NOT NULL DEFAULT '', stage TEXT NOT NULL DEFAULT '选题',
              goal TEXT NOT NULL DEFAULT '', method TEXT NOT NULL DEFAULT '',
              dataset TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS records (
              id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL,
              user_id TEXT NOT NULL, type TEXT NOT NULL, text TEXT NOT NULL,
              date TEXT, created_at TEXT NOT NULL,
              FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS documents (
              id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL,
              user_id TEXT NOT NULL, name TEXT NOT NULL, file_type TEXT NOT NULL,
              path TEXT NOT NULL, created_at TEXT NOT NULL,
              FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS chunks (
              id INTEGER PRIMARY KEY AUTOINCREMENT, document_id INTEGER NOT NULL,
              project_id INTEGER NOT NULL, user_id TEXT NOT NULL,
              locator TEXT NOT NULL, content TEXT NOT NULL,
              FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
              chunk_id INTEGER NOT NULL, model TEXT NOT NULL,
              vector_json TEXT NOT NULL, dimension INTEGER NOT NULL,
              updated_at TEXT NOT NULL,
              PRIMARY KEY(chunk_id, model),
              FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS messages (
              id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER,
              user_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tasks (
              id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL,
              user_id TEXT NOT NULL, title TEXT NOT NULL, status TEXT NOT NULL,
              success_criterion TEXT NOT NULL DEFAULT '', due_date TEXT,
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
              FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS experiments (
              id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL,
              user_id TEXT NOT NULL, hypothesis TEXT NOT NULL, change_text TEXT NOT NULL DEFAULT '',
              result TEXT NOT NULL DEFAULT '', metric TEXT NOT NULL DEFAULT '', conclusion TEXT NOT NULL DEFAULT '',
              next_step TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
              FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS evidence_claims (
              id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL,
              user_id TEXT NOT NULL, claim TEXT NOT NULL, status TEXT NOT NULL,
              evidence TEXT NOT NULL DEFAULT '', gap TEXT NOT NULL DEFAULT '', next_action TEXT NOT NULL DEFAULT '',
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
              FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS feedback (
              id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER,
              user_id TEXT NOT NULL, rating TEXT NOT NULL, response_excerpt TEXT NOT NULL,
              note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS training_plans (
              id INTEGER PRIMARY KEY AUTOINCREMENT, project_id INTEGER NOT NULL,
              user_id TEXT NOT NULL, goal TEXT NOT NULL, days_per_week INTEGER NOT NULL,
              minutes_per_day INTEGER NOT NULL, focus_dimension TEXT NOT NULL,
              status TEXT NOT NULL DEFAULT 'active', adaptation_note TEXT NOT NULL DEFAULT '',
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
              FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS training_items (
              id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id INTEGER NOT NULL,
              project_id INTEGER NOT NULL, user_id TEXT NOT NULL, day_number INTEGER NOT NULL,
              dimension TEXT NOT NULL, title TEXT NOT NULL, instruction TEXT NOT NULL,
              evidence_type TEXT NOT NULL, success_criterion TEXT NOT NULL,
              status TEXT NOT NULL DEFAULT 'todo', submission TEXT NOT NULL DEFAULT '',
              feedback TEXT NOT NULL DEFAULT '', score INTEGER,
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
              FOREIGN KEY(plan_id) REFERENCES training_plans(id) ON DELETE CASCADE,
              FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_project_user ON projects(user_id);
            CREATE INDEX IF NOT EXISTS idx_chunk_project ON chunks(project_id, user_id);
            CREATE INDEX IF NOT EXISTS idx_embedding_model ON chunk_embeddings(model);
            CREATE INDEX IF NOT EXISTS idx_task_project ON tasks(project_id, user_id);
            CREATE INDEX IF NOT EXISTS idx_experiment_project ON experiments(project_id, user_id);
            CREATE INDEX IF NOT EXISTS idx_claim_project ON evidence_claims(project_id, user_id);
            CREATE INDEX IF NOT EXISTS idx_training_plan_project ON training_plans(project_id, user_id);
            CREATE INDEX IF NOT EXISTS idx_training_item_plan ON training_items(plan_id, user_id);
            """
        )


def rows(items: list[sqlite3.Row]) -> list[dict]:
    return [dict(item) for item in items]


def list_projects(user_id: str) -> list[dict]:
    with connect() as db:
        return rows(db.execute(
            "SELECT * FROM projects WHERE user_id=? AND name<>? ORDER BY updated_at DESC",
            (user_id, SESSION_PROJECT_NAME),
        ).fetchall())


def ensure_session_project(user_id: str) -> dict:
    """为自由聊天保存临时材料；该内部项目不会出现在用户项目列表中。"""
    with connect() as db:
        item = db.execute(
            "SELECT * FROM projects WHERE user_id=? AND name=? ORDER BY id LIMIT 1",
            (user_id, SESSION_PROJECT_NAME),
        ).fetchone()
        if item:
            return dict(item)
        timestamp = now()
        cursor = db.execute(
            "INSERT INTO projects(user_id,name,topic,stage,goal,method,dataset,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (user_id, SESSION_PROJECT_NAME, "", "临时会话", "", "", "", timestamp, timestamp),
        )
        project_id = int(cursor.lastrowid)
    return get_project(project_id, user_id) or {}


def is_session_project(project: dict | None) -> bool:
    return bool(project and project.get("name") == SESSION_PROJECT_NAME)


def get_project(project_id: int, user_id: str) -> dict | None:
    with connect() as db:
        item = db.execute("SELECT * FROM projects WHERE id=? AND user_id=?", (project_id, user_id)).fetchone()
        return dict(item) if item else None


def save_project(data: ProjectInput, user_id: str, project_id: int | None = None) -> dict:
    timestamp = now()
    with connect() as db:
        if project_id:
            db.execute(
                "UPDATE projects SET name=?,topic=?,stage=?,goal=?,method=?,dataset=?,updated_at=? WHERE id=? AND user_id=?",
                (data.name, data.topic, data.stage, data.goal, data.method, data.dataset, timestamp, project_id, user_id),
            )
            if db.total_changes == 0:
                raise KeyError("项目不存在")
        else:
            cursor = db.execute(
                "INSERT INTO projects(user_id,name,topic,stage,goal,method,dataset,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (user_id, data.name, data.topic, data.stage, data.goal, data.method, data.dataset, timestamp, timestamp),
            )
            project_id = int(cursor.lastrowid)
    return get_project(project_id, user_id) or {}


def delete_project(project_id: int, user_id: str) -> bool:
    with connect() as db:
        docs = db.execute("SELECT path FROM documents WHERE project_id=? AND user_id=?", (project_id, user_id)).fetchall()
        db.execute("DELETE FROM messages WHERE project_id=? AND user_id=?", (project_id, user_id))
        cursor = db.execute("DELETE FROM projects WHERE id=? AND user_id=?", (project_id, user_id))
    for doc in docs:
        path = Path(doc["path"])
        if path.is_file() and UPLOAD_DIR in path.parents:
            path.unlink(missing_ok=True)
    return cursor.rowcount > 0


def add_record(project_id: int, user_id: str, data: RecordInput) -> dict:
    with connect() as db:
        cursor = db.execute(
            "INSERT INTO records(project_id,user_id,type,text,date,created_at) VALUES(?,?,?,?,?,?)",
            (project_id, user_id, data.type, data.text, data.date, now()),
        )
        item = db.execute("SELECT * FROM records WHERE id=?", (cursor.lastrowid,)).fetchone()
        db.execute("UPDATE projects SET updated_at=? WHERE id=? AND user_id=?", (now(), project_id, user_id))
    return dict(item)


def list_records(project_id: int, user_id: str) -> list[dict]:
    with connect() as db:
        return rows(db.execute("SELECT * FROM records WHERE project_id=? AND user_id=? ORDER BY id", (project_id, user_id)).fetchall())


def list_tasks(project_id: int, user_id: str) -> list[dict]:
    with connect() as db:
        return rows(db.execute("SELECT * FROM tasks WHERE project_id=? AND user_id=? ORDER BY CASE status WHEN 'doing' THEN 0 WHEN 'blocked' THEN 1 WHEN 'todo' THEN 2 ELSE 3 END,id DESC",(project_id,user_id)).fetchall())


def add_task(project_id: int, user_id: str, data: TaskInput) -> dict:
    timestamp=now()
    with connect() as db:
        cursor=db.execute("INSERT INTO tasks(project_id,user_id,title,status,success_criterion,due_date,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",(project_id,user_id,data.title,data.status,data.success_criterion,data.due_date,timestamp,timestamp))
        item=db.execute("SELECT * FROM tasks WHERE id=?",(cursor.lastrowid,)).fetchone()
    return dict(item)


def update_task(task_id: int, user_id: str, data: TaskInput) -> dict | None:
    with connect() as db:
        cursor=db.execute("UPDATE tasks SET title=?,status=?,success_criterion=?,due_date=?,updated_at=? WHERE id=? AND user_id=?",(data.title,data.status,data.success_criterion,data.due_date,now(),task_id,user_id))
        if not cursor.rowcount:return None
        item=db.execute("SELECT * FROM tasks WHERE id=?",(task_id,)).fetchone()
    return dict(item)


def create_training_plan(project_id: int, user_id: str, data: TrainingPlanInput, focus_dimension: str, items: list[dict]) -> dict:
    timestamp=now()
    with connect() as db:
        db.execute("UPDATE training_plans SET status='archived',updated_at=? WHERE project_id=? AND user_id=? AND status='active'",(timestamp,project_id,user_id))
        cursor=db.execute("INSERT INTO training_plans(project_id,user_id,goal,days_per_week,minutes_per_day,focus_dimension,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?, ?,?)",(project_id,user_id,data.goal,data.days_per_week,data.minutes_per_day,focus_dimension,"active",timestamp,timestamp))
        plan_id=int(cursor.lastrowid)
        db.executemany("INSERT INTO training_items(plan_id,project_id,user_id,day_number,dimension,title,instruction,evidence_type,success_criterion,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",[(plan_id,project_id,user_id,item["day_number"],item["dimension"],item["title"],item["instruction"],item["evidence_type"],item["success_criterion"],"todo",timestamp,timestamp) for item in items])
    return get_training_plan(project_id,user_id) or {}


def get_training_plan(project_id: int, user_id: str) -> dict | None:
    with connect() as db:
        plan=db.execute("SELECT * FROM training_plans WHERE project_id=? AND user_id=? AND status='active' ORDER BY id DESC LIMIT 1",(project_id,user_id)).fetchone()
        if not plan:return None
        result=_training_plan_result(db,plan,user_id)
    return result


def _training_plan_result(db:sqlite3.Connection,plan:sqlite3.Row,user_id:str)->dict:
    result=dict(plan)
    result["items"]=rows(db.execute("SELECT * FROM training_items WHERE plan_id=? AND user_id=? ORDER BY day_number,id",(plan["id"],user_id)).fetchall())
    start=datetime.fromisoformat(result["created_at"]).date()
    today=datetime.now().date()
    for item in result["items"]:
        scheduled=start+timedelta(days=item["day_number"]-1)
        item["scheduled_date"]=scheduled.isoformat()
        item["available_today"]=scheduled<=today
    completed=sum(1 for item in result["items"] if item["status"]=="done")
    skipped=sum(1 for item in result["items"] if item["status"]=="skipped")
    result["completed_count"]=completed
    result["skipped_count"]=skipped
    result["resolved_count"]=completed+skipped
    result["progress_percent"]=round((completed+skipped)*100/max(1,len(result["items"])))
    return result


def list_training_plans(project_id:int,user_id:str)->list[dict]:
    with connect() as db:
        plans=db.execute("SELECT * FROM training_plans WHERE project_id=? AND user_id=? ORDER BY id DESC",(project_id,user_id)).fetchall()
        return [_training_plan_result(db,plan,user_id) for plan in plans]


def get_training_item(item_id: int, user_id: str) -> dict | None:
    with connect() as db:
        item=db.execute("SELECT i.*,p.created_at AS plan_created_at FROM training_items i JOIN training_plans p ON p.id=i.plan_id WHERE i.id=? AND i.user_id=?",(item_id,user_id)).fetchone()
    return dict(item) if item else None


def complete_training_item(item_id: int, user_id: str, submission: str, feedback: str, score: int) -> dict | None:
    timestamp=now()
    with connect() as db:
        cursor=db.execute("UPDATE training_items SET status='done',submission=?,feedback=?,score=?,updated_at=? WHERE id=? AND user_id=?",(submission,feedback,max(0,min(100,score)),timestamp,item_id,user_id))
        if not cursor.rowcount:return None
        item=db.execute("SELECT * FROM training_items WHERE id=?",(item_id,)).fetchone()
    return dict(item)


def update_training_item_action(item_id:int,user_id:str,action:str)->dict|None:
    timestamp=now()
    with connect() as db:
        item=db.execute("SELECT * FROM training_items WHERE id=? AND user_id=?",(item_id,user_id)).fetchone()
        if not item:return None
        if action=="retry":
            db.execute("UPDATE training_items SET status='todo',submission='',feedback='',score=NULL,updated_at=? WHERE id=? AND user_id=?",(timestamp,item_id,user_id))
        elif action=="skip":
            db.execute("UPDATE training_items SET status='skipped',feedback='用户主动跳过',updated_at=? WHERE id=? AND user_id=?",(timestamp,item_id,user_id))
        elif action=="postpone":
            next_item=db.execute("SELECT * FROM training_items WHERE plan_id=? AND user_id=? AND status='todo' AND id<>? ORDER BY day_number,id LIMIT 1",(item["plan_id"],user_id,item_id)).fetchone()
            if next_item:
                db.execute("UPDATE training_items SET day_number=?,updated_at=? WHERE id=?",(item["day_number"],timestamp,next_item["id"]))
                db.execute("UPDATE training_items SET day_number=?,updated_at=? WHERE id=?",(next_item["day_number"],timestamp,item_id))
        updated=db.execute("SELECT * FROM training_items WHERE id=?",(item_id,)).fetchone()
    return dict(updated)


def adapt_next_training_item(plan_id: int, user_id: str, dimension: str, note: str, template: dict | None = None) -> dict | None:
    timestamp=now()
    with connect() as db:
        next_item=db.execute("SELECT * FROM training_items WHERE plan_id=? AND user_id=? AND status='todo' ORDER BY day_number,id LIMIT 1",(plan_id,user_id)).fetchone()
        db.execute("UPDATE training_plans SET adaptation_note=?,updated_at=? WHERE id=? AND user_id=?",(note,timestamp,plan_id,user_id))
        if not next_item:return None
        template=template or {}
        db.execute("UPDATE training_items SET dimension=?,title=?,instruction=?,evidence_type=?,success_criterion=?,updated_at=? WHERE id=?",(dimension,template.get("title",next_item["title"]),f"补强任务：{note} {template.get('instruction',next_item['instruction'])}",template.get("evidence_type",next_item["evidence_type"]),template.get("success",next_item["success_criterion"]),timestamp,next_item["id"]))
        updated=db.execute("SELECT * FROM training_items WHERE id=?",(next_item["id"],)).fetchone()
    return dict(updated)


def list_experiments(project_id: int, user_id: str) -> list[dict]:
    with connect() as db:
        return rows(db.execute("SELECT * FROM experiments WHERE project_id=? AND user_id=? ORDER BY id DESC",(project_id,user_id)).fetchall())


def add_experiment(project_id: int, user_id: str, data: ExperimentInput) -> dict:
    with connect() as db:
        cursor=db.execute("INSERT INTO experiments(project_id,user_id,hypothesis,change_text,result,metric,conclusion,next_step,created_at) VALUES(?,?,?,?,?,?,?,?,?)",(project_id,user_id,data.hypothesis,data.change,data.result,data.metric,data.conclusion,data.next_step,now()))
        item=db.execute("SELECT * FROM experiments WHERE id=?",(cursor.lastrowid,)).fetchone()
    return dict(item)


def list_claims(project_id: int, user_id: str) -> list[dict]:
    with connect() as db:
        return rows(db.execute("SELECT * FROM evidence_claims WHERE project_id=? AND user_id=? ORDER BY id DESC",(project_id,user_id)).fetchall())


def add_claim(project_id: int, user_id: str, data: EvidenceClaimInput) -> dict:
    timestamp=now()
    with connect() as db:
        cursor=db.execute("INSERT INTO evidence_claims(project_id,user_id,claim,status,evidence,gap,next_action,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",(project_id,user_id,data.claim,data.status,data.evidence,data.gap,data.next_action,timestamp,timestamp))
        item=db.execute("SELECT * FROM evidence_claims WHERE id=?",(cursor.lastrowid,)).fetchone()
    return dict(item)


def add_feedback(project_id: int | None, user_id: str, data: FeedbackInput) -> dict:
    with connect() as db:
        cursor=db.execute("INSERT INTO feedback(project_id,user_id,rating,response_excerpt,note,created_at) VALUES(?,?,?,?,?,?)",(project_id,user_id,data.rating,data.response_excerpt,data.note,now()))
        item=db.execute("SELECT * FROM feedback WHERE id=?",(cursor.lastrowid,)).fetchone()
    return dict(item)


def add_document(project_id: int, user_id: str, name: str, file_type: str, path: str, chunks: list[tuple[str, str]]) -> dict:
    with connect() as db:
        cursor = db.execute(
            "INSERT INTO documents(project_id,user_id,name,file_type,path,created_at) VALUES(?,?,?,?,?,?)",
            (project_id, user_id, name, file_type, path, now()),
        )
        document_id = int(cursor.lastrowid)
        db.executemany(
            "INSERT INTO chunks(document_id,project_id,user_id,locator,content) VALUES(?,?,?,?,?)",
            [(document_id, project_id, user_id, locator, content) for locator, content in chunks],
        )
        item = db.execute("SELECT id,project_id,name,file_type,created_at FROM documents WHERE id=?", (document_id,)).fetchone()
    return dict(item)


def list_documents(project_id: int, user_id: str) -> list[dict]:
    with connect() as db:
        return rows(db.execute("SELECT id,project_id,name,file_type,created_at FROM documents WHERE project_id=? AND user_id=? ORDER BY id DESC", (project_id, user_id)).fetchall())


def get_document(document_id: int, user_id: str) -> dict | None:
    with connect() as db:
        item = db.execute(
            "SELECT id,project_id,name,file_type,created_at FROM documents WHERE id=? AND user_id=?",
            (document_id, user_id),
        ).fetchone()
        return dict(item) if item else None


def delete_document(document_id: int, user_id: str) -> bool:
    with connect() as db:
        item = db.execute("SELECT path FROM documents WHERE id=? AND user_id=?", (document_id, user_id)).fetchone()
        if not item:
            return False
        cursor = db.execute("DELETE FROM documents WHERE id=? AND user_id=?", (document_id, user_id))
    path = Path(item["path"])
    if path.is_file() and UPLOAD_DIR in path.parents:
        path.unlink(missing_ok=True)
    return cursor.rowcount > 0


def attach_session_documents(project_id: int, user_id: str) -> int:
    target = get_project(project_id, user_id)
    if not target or is_session_project(target):
        return 0
    session = ensure_session_project(user_id)
    with connect() as db:
        document_ids = [row["id"] for row in db.execute(
            "SELECT id FROM documents WHERE project_id=? AND user_id=?", (session["id"], user_id)
        ).fetchall()]
        if not document_ids:
            return 0
        placeholders = ",".join("?" for _ in document_ids)
        db.execute(f"UPDATE documents SET project_id=? WHERE id IN ({placeholders}) AND user_id=?", (project_id, *document_ids, user_id))
        db.execute(f"UPDATE chunks SET project_id=? WHERE document_id IN ({placeholders}) AND user_id=?", (project_id, *document_ids, user_id))
        db.execute("UPDATE projects SET updated_at=? WHERE id=? AND user_id=?", (now(), project_id, user_id))
    return len(document_ids)


def document_chunks(document_id: int, user_id: str, limit: int = 18) -> list[dict]:
    """按全文位置均匀取样，兼顾长文献开头、主体与结尾。"""
    with connect() as db:
        items = rows(db.execute(
            "SELECT c.id,c.locator,c.content,d.name FROM chunks c JOIN documents d ON d.id=c.document_id "
            "WHERE c.document_id=? AND c.user_id=? ORDER BY c.id",
            (document_id, user_id),
        ).fetchall())
    if len(items) <= limit:
        return items
    indexes = sorted({round(i * (len(items) - 1) / (limit - 1)) for i in range(limit)})
    return [items[index] for index in indexes]


def project_chunks(project_id: int, user_id: str) -> list[dict]:
    """读取项目全部材料片段，供混合检索统一召回。"""
    with connect() as db:
        return rows(db.execute(
            "SELECT c.id,c.document_id,c.locator,c.content,d.name FROM chunks c "
            "JOIN documents d ON d.id=c.document_id "
            "WHERE c.project_id=? AND c.user_id=? ORDER BY c.id",
            (project_id, user_id),
        ).fetchall())


def all_document_chunks(document_id: int, user_id: str) -> list[dict]:
    """读取单篇文献的全部片段。"""
    with connect() as db:
        return rows(db.execute(
            "SELECT c.id,c.document_id,c.locator,c.content,d.name FROM chunks c "
            "JOIN documents d ON d.id=c.document_id "
            "WHERE c.document_id=? AND c.user_id=? ORDER BY c.id",
            (document_id, user_id),
        ).fetchall())


def get_chunk_embeddings(chunk_ids: list[int], model: str) -> dict[int, list[float]]:
    """批量读取向量缓存；模型变化时不会误用旧向量。"""
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" for _ in chunk_ids)
    with connect() as db:
        items = db.execute(
            f"SELECT chunk_id,vector_json FROM chunk_embeddings WHERE model=? AND chunk_id IN ({placeholders})",
            (model, *chunk_ids),
        ).fetchall()
    result: dict[int, list[float]] = {}
    for item in items:
        try:
            vector = json.loads(item["vector_json"])
            if isinstance(vector, list) and vector:
                result[int(item["chunk_id"])] = [float(value) for value in vector]
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
    return result


def save_chunk_embeddings(vectors: dict[int, list[float]], model: str) -> None:
    """写入向量缓存，避免每次提问重复计算全部文献。"""
    if not vectors:
        return
    timestamp = now()
    with connect() as db:
        db.executemany(
            "INSERT INTO chunk_embeddings(chunk_id,model,vector_json,dimension,updated_at) VALUES(?,?,?,?,?) "
            "ON CONFLICT(chunk_id,model) DO UPDATE SET vector_json=excluded.vector_json,"
            "dimension=excluded.dimension,updated_at=excluded.updated_at",
            [
                (chunk_id, model, json.dumps(vector, separators=(",", ":")), len(vector), timestamp)
                for chunk_id, vector in vectors.items()
            ],
        )


QUERY_EXPANSIONS = {
    "转载": ["syndication", "republished report", "copied report", "duplicate evidence", "near duplicate"],
    "来源": ["source provenance", "information source", "source reliability", "source credibility"],
    "依赖": ["source dependency", "source dependence", "dependent sources", "correlated sources"],
    "证据": ["evidence", "support", "claim", "fact"],
    "创新": ["innovation", "novel", "contribution", "improvement"],
    "核心": ["abstract", "introduction", "method", "results", "conclusion"],
    "结构": ["abstract", "introduction", "method", "experiment", "results", "conclusion", "appendix"],
    "方法": ["method", "approach", "framework", "algorithm", "implementation"],
    "检索": ["retrieval", "retrieve", "rank", "ranking"],
    "图": ["graph", "node", "edge", "pagerank", "ppr"],
    "实验": ["experiment", "evaluation", "benchmark", "dataset", "metric"],
    "消融": ["ablation", "component", "variant"],
    "局限": ["limitation", "failure", "weakness", "future work"],
    "结论": ["conclusion", "result", "finding"],
    "文献": ["paper", "study", "abstract", "introduction", "conclusion"],
    "论文": ["paper", "study", "abstract", "introduction", "conclusion"],
}


def query_terms(query: str) -> set[str]:
    """生成适合中英文科研材料的检索词，并为常见中文意图补充英文术语。"""
    tokens: set[str] = set()
    normalized = query.lower()
    for part in re.findall(r"[A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", normalized):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            tokens.update(part[index:index + 2] for index in range(len(part) - 1))
        else:
            tokens.add(part)
    for cue, expansions in QUERY_EXPANSIONS.items():
        if cue in normalized:
            tokens.update(expansions)
    return {token.strip() for token in tokens if len(token.strip()) >= 2}


def lexical_tokens(text: str) -> list[str]:
    """对中英文科研文本做轻量分词，中文使用二元词组以避免额外分词依赖。"""
    tokens: list[str] = []
    for part in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", text.lower()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            if len(part) == 1:
                tokens.append(part)
            else:
                tokens.extend(part[index:index + 2] for index in range(len(part) - 1))
        else:
            tokens.append(part)
    return tokens


def rank_chunks(items: list[dict], query: str, limit: int = 5) -> list[dict]:
    """使用 BM25 排序；没有词法命中时返回空列表，不拿无关片段冒充证据。"""
    expanded_terms = query_terms(query)
    query_tokens = lexical_tokens(query)
    for term in expanded_terms:
        query_tokens.extend(lexical_tokens(term))
    query_tokens = list(dict.fromkeys(query_tokens))
    if not items or not query_tokens:
        return []
    documents = [lexical_tokens(item["content"]) for item in items]
    lengths = [len(tokens) for tokens in documents]
    average_length = sum(lengths) / len(lengths) if lengths else 1.0
    document_frequency = Counter()
    for tokens in documents:
        document_frequency.update(set(tokens) & set(query_tokens))
    total = len(documents)
    k1, b = 1.5, 0.75
    ranked: list[dict] = []
    for item, content, document_tokens, length in zip(items, (item["content"].lower() for item in items), documents, lengths):
        cross_language_reprint_query = "转载" in query and not re.search(r"[\u4e00-\u9fff]", content)
        if cross_language_reprint_query and not any(
            phrase in content for phrase in ("syndication", "republished report", "copied report", "duplicate evidence", "near duplicate")
        ):
            continue
        term_frequency = Counter(document_tokens)
        score = 0.0
        matched: list[str] = []
        for token in query_tokens:
            frequency = term_frequency[token]
            if not frequency:
                continue
            matched.append(token)
            frequency_in_documents = document_frequency[token]
            idf = math.log(1 + (total - frequency_in_documents + 0.5) / (frequency_in_documents + 0.5))
            denominator = frequency + k1 * (1 - b + b * length / max(average_length, 1.0))
            score += idf * frequency * (k1 + 1) / denominator
        candidate = dict(item)
        candidate["score"] = round(score, 4)
        candidate["bm25_score"] = round(score, 4)
        candidate["matched_terms"] = sorted(matched)
        candidate["retrieval_method"] = "bm25"
        if score > 0:
            ranked.append(candidate)
    ranked.sort(key=lambda item: (item["score"], -item["id"]), reverse=True)
    return ranked[:limit]


def search_chunks(project_id: int, user_id: str, query: str, limit: int = 5) -> list[dict]:
    return rank_chunks(project_chunks(project_id, user_id), query, limit)


def search_document_chunks(document_id: int, user_id: str, query: str, limit: int = 14) -> list[dict]:
    return rank_chunks(all_document_chunks(document_id, user_id), query, limit)


def save_message(project_id: int | None, user_id: str, role: str, content: str) -> None:
    with connect() as db:
        db.execute("INSERT INTO messages(project_id,user_id,role,content,created_at) VALUES(?,?,?,?,?)", (project_id, user_id, role, content, now()))


def list_messages(project_id: int | None, user_id: str, limit: int = 80) -> list[dict]:
    with connect() as db:
        if project_id is None:
            items = db.execute(
                "SELECT id,project_id,role,content,created_at FROM messages "
                "WHERE user_id=? AND project_id IS NULL ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        else:
            if not get_project(project_id, user_id):
                return []
            items = db.execute(
                "SELECT id,project_id,role,content,created_at FROM messages "
                "WHERE user_id=? AND project_id=? ORDER BY id DESC LIMIT ?",
                (user_id, project_id, limit),
            ).fetchall()
    return list(reversed(rows(items)))


def export_project(project_id: int, user_id: str) -> dict | None:
    project = get_project(project_id, user_id)
    if not project:
        return None
    project["records"] = list_records(project_id, user_id)
    project["documents"] = list_documents(project_id, user_id)
    project["tasks"] = list_tasks(project_id, user_id)
    project["experiments"] = list_experiments(project_id, user_id)
    project["evidence_claims"] = list_claims(project_id, user_id)
    project["training_plan"] = get_training_plan(project_id, user_id)
    return project
