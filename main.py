from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Any, Dict
from exploreit_ai import ExploreItAI

app = FastAPI(title="ExploreIt AI API")
ai = ExploreItAI()

# CORS (Adjust allow_origins in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------- Request Models -----------------
class UserInput(BaseModel):
    user_id: str
    age: Optional[int] = None
    query: Optional[str] = None

class InteractionInput(BaseModel):
    user_id: str
    event_id: str
    interaction_type: str
    duration: Optional[int] = None
    satisfaction: Optional[int] = None

# ----------------- Helper -----------------
def serialize(obj: Any) -> Any:
    """Convert NumPy / pandas objects to native Python types."""
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "to_dict"):
        return {k: serialize(v) for k, v in obj.to_dict().items()}
    if isinstance(obj, dict):
        return {k: serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [serialize(i) for i in obj]
    return obj

# ----------------- Routes -----------------
@app.get("/")
def root():
    return {"status": "ok", "message": "ExploreIt AI backend running"}

@app.post("/onboard")
def onboard_user(user: UserInput):
    try:
        recs = ai.onboard_new_user(user.user_id, user.age or 25)
        return {"recommendations": serialize(recs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to onboard: {str(e)}")

@app.post("/recommend")
def recommend(user: UserInput):
    try:
        recs = ai.get_recommendations(user.user_id)
        return {"recommendations": serialize(recs)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to recommend: {str(e)}")

@app.post("/search")
def search(user: UserInput):
    try:
        results = ai.process_search_query(user.user_id, user.query or "")
        return {
            "results": [
                {
                    "event": serialize(r["event"]),
                    "score": serialize(r.get("relevance_score", 0))
                } for r in results
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to search: {str(e)}")

@app.post("/track")
def track_interaction(data: InteractionInput):
    try:
        ai.track_user_interaction(
            data.user_id,
            data.event_id,
            data.interaction_type,
            data.duration,
            data.satisfaction
        )
        return {"message": "Interaction tracked"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to track: {str(e)}")

@app.get("/analytics/{user_id}")
def analytics(user_id: str):
    try:
        data = ai.get_user_analytics(user_id)
        if not data:
            raise HTTPException(status_code=404, detail="User not found")
        return {"analytics": serialize(data)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch analytics: {str(e)}")

# ----------------- Admin -----------------
@app.post("/admin/force_retrain")
def admin_retrain():
    try:
        ai.force_retrain()
        return {"message": "Retraining started"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrain: {str(e)}")

@app.post("/admin/reset_models")
def admin_reset():
    try:
        ai.reset_models()
        return {"message": "Models reset"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reset: {str(e)}")
