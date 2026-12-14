import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from decosearch.client import (
    GroqAPIError,
    GroqAuthenticationError,
    GroqModelError,
)
from decosearch.config import get_groq_api_key, groq_key_unavailable_message
from src.confidence_pruner.pipeline import ConfidenceGatedPruner
from src.confidence_pruner.schema.loader import SchemaLoader
from src.confidence_pruner.types import RoutingDecision
from src.decosearch.pipeline import DecoSearchPipeline


ROOT = Path(__file__).resolve().parent
SCHEMA_PATH = ROOT / "examples" / "enterprise_schema.json"
DB_PATH = ROOT / "examples" / "enterprise.sqlite"

schema = SchemaLoader.from_json_file(SCHEMA_PATH)
pruner = ConfidenceGatedPruner(
    schema=schema,
    use_dynamic_knee=True,
    min_candidates=3,
    max_candidates=20,
    max_bridge_hops=2,
    column_similarity_threshold=0.30,
    variance_threshold=0.18,
    dense_backend="fast",
    cross_encoder_backend="fast",
)

app = FastAPI(
    title="TTS-BIRD API",
    version="0.2.0",
    description="Confidence-gated enterprise Text-to-SQL backend",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

query_store: Dict[str, Dict[str, Any]] = {}


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    evidence: Optional[str] = None


def serialize_schema() -> Dict[str, Any]:
    tables = []
    relationships = []
    for name, table in schema.tables.items():
        tables.append({
            "name": name,
            "description": table.description,
            "columns": [
                {
                    "name": col.name,
                    "data_type": col.data_type,
                    "is_primary_key": col.is_primary_key,
                    "is_foreign_key": col.is_foreign_key,
                    "foreign_key_to": col.foreign_key_to,
                    "description": col.description,
                }
                for col in table.columns
            ],
        })
    for fk in schema.foreign_keys:
        relationships.append({
            "from_table": fk.from_table,
            "from_column": fk.from_column,
            "to_table": fk.to_table,
            "to_column": fk.to_column,
        })
    return {
        "database": schema.db_id,
        "description": schema.description,
        "table_count": len(tables),
        "tables": tables,
        "relationships": relationships,
    }


@app.get("/api/health")
def health():
    groq_configured = bool(get_groq_api_key())
    return {
        "status": "healthy",
        "database": str(DB_PATH),
        "database_available": DB_PATH.exists(),
        "groq_configured": groq_configured,
        "schema_tables": len(schema.tables),
        "version": "0.2.0",
    }


@app.get("/api/schema")
def get_schema():
    return serialize_schema()


@app.get("/api/schema/tables")
def get_tables():
    return {"tables": serialize_schema()["tables"]}


@app.post("/api/query")
def run_query(payload: QueryRequest):
    query_id = str(uuid.uuid4())
    pruning = pruner.prune(payload.question, evidence=payload.evidence)

    groq_configured = bool(get_groq_api_key())
    deco = None
    deco_payload: Optional[Dict[str, Any]] = None

    if pruning.routing_decision == RoutingDecision.DECO_SEARCH:
        if groq_configured:
            try:
                deco = DecoSearchPipeline(db_path=str(DB_PATH)).run(
                    question=payload.question,
                    schema=schema,
                    pruning_result=pruning,
                    evidence=payload.evidence,
                )
            except GroqAuthenticationError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            except GroqModelError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            except GroqAPIError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            deco_payload = deco.model_dump(mode="json")
        else:
            deco_payload = {
                "query": payload.question,
                "generated_sql": "",
                "branch_used": None,
                "judger_result": None,
                "branch_a_attempted": False,
                "branch_a_error": None,
                "dag_graph": None,
                "refinement_iterations": 0,
                "refinement_history": [],
                "execution_result": None,
                "escalate_to_spider_agent": False,
                "escalation_reason": "Groq API key not configured",
                "locked_subgraph_tables": pruning.selected_tables,
                "unavailable_reason": groq_key_unavailable_message(),
            }
    else:
        deco_payload = {
            "query": payload.question,
            "generated_sql": "",
            "branch_used": None,
            "judger_result": None,
            "execution_result": None,
            "escalate_to_spider_agent": True,
            "escalation_reason": "Low confidence subgraph margin",
            "locked_subgraph_tables": pruning.selected_tables,
        }

    detailed_scores = {
        name: score.model_dump(mode="json")
        for name, score in pruning.detailed_scores.items()
    }
    execution_result = deco_payload.get("execution_result")
    generated_sql = (
        (execution_result or {}).get("executed_sql")
        or deco_payload.get("generated_sql")
        or ""
    )
    execution_status = (
        "NOT_EXECUTED"
        if execution_result is None
        else "SUCCESS" if execution_result.get("success") else "FAILED"
    )
    query_results = None
    if execution_result is not None:
        query_results = {
            "column_names": execution_result.get("column_names", []),
            "rows": execution_result.get("rows", []),
            "row_count": execution_result.get("row_count", 0),
        }
    column_pruning = {
        name: result.model_dump(mode="json")
        for name, result in pruning.column_pruning.items()
    }
    clusters = [cluster.model_dump(mode="json") for cluster in pruning.clusters]

    response = {
        "query_id": query_id,
        "question": payload.question,
        "generated_sql": generated_sql,
        "execution_status": execution_status,
        "execution_error": (execution_result or {}).get("error_message"),
        "query_results": query_results,
        "selected_tables": pruning.selected_tables,
        "bridge_tables": pruning.bridge_tables,
        "retrieval_results": detailed_scores,
        "rrf_results": {
            name: {"rrf_score": score.rrf_score, "sparse_rank": score.sparse_rank, "dense_rank": score.dense_rank}
            for name, score in pruning.detailed_scores.items()
        },
        "graph_expanded_tables": pruning.selected_tables,
        "retained_columns": column_pruning,
        "cross_encoder_scores": {
            name: score.cross_encoder_score
            for name, score in pruning.detailed_scores.items()
        },
        "confidence_scores": pruning.table_scores,
        "confidence_margin": pruning.margin,
        "confidence_threshold": 0.18,
        "subgraph_variance": pruning.subgraph_variance,
        "routing_decision": pruning.routing_decision.value,
        "routing_reason": pruning.routing_reason,
        "primary_subgraph": pruning.primary_subgraph.model_dump(mode="json") if pruning.primary_subgraph else None,
        "runner_up_subgraph": pruning.runner_up_subgraph.model_dump(mode="json") if pruning.runner_up_subgraph else None,
        "clusters": clusters,
        "execution_metadata": pruning.execution_metadata,
        "deco_search": deco_payload,
        "groq_configured": groq_configured,
    }
    query_store[query_id] = response
    return response


@app.get("/api/query/{query_id}")
def get_query(query_id: str):
    if query_id not in query_store:
        raise HTTPException(status_code=404, detail="Query not found")
    return query_store[query_id]


@app.get("/api/query/{query_id}/events")
def get_events(query_id: str):
    if query_id not in query_store:
        raise HTTPException(status_code=404, detail="Query not found")

    def stream():
        yield "event: snapshot\ndata: complete\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/api/benchmarks")
def benchmarks():
    return {
        "source": "Repository metadata",
        "measured": {
            "test_suite": "Tests are available in /tests",
            "test_count_claimed_by_readme": 42,
            "database_tables": len(schema.tables),
        },
        "unmeasured": [
            "retrieval performance",
            "confidence margin distribution",
            "SQL execution success rate",
            "query latency distribution",
            "direct SQL vs DAG routing",
            "token usage and cost",
        ],
    }


@app.post("/api/demo/reset")
def reset_demo():
    query_store.clear()
    return {"status": "reset", "mode": "live"}
