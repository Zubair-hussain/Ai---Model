import os
import json
import joblib
import sqlite3
from datetime import datetime, timedelta, date
from collections import defaultdict

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import MiniBatchKMeans
from xgboost import XGBClassifier
import warnings

warnings.filterwarnings("ignore")

# ------------------ PATH SETUP (Colab/Jupyter-safe) ------------------
BASE_DIR = os.getcwd()
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "satisfaction_model.pkl")
VECT_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
KMEANS_PATH = os.path.join(MODEL_DIR, "kmeans.pkl")
DB_PATH = os.path.join(DATA_DIR, "exploreit.db")


class ExploreItAI:
    """
    Local, per-user, lightweight recommender with weekly rolling memory:
      - Keeps Sunday seed(s), prunes Mon-Sat each Sunday
      - Models & DB saved to ./models and ./data
      - Auto-retrain from local interactions (threshold)
      - Hybrid recommendations + trending + TF-IDF search
    """

    AUTO_RETRAIN_THRESHOLD = 200  # interactions to trigger retrain
    N_CLUSTERS = 4
    EXPLORE_RATE = 0.12
    TREND_WINDOW_HOURS = 48
    TREND_GROWTH_THRESHOLD = 1.5

    def __init__(self):
        # DB
        self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._setup_db_tables()

        # data & models
        self.events_data = self.generate_sample_events()
        self.user_profiles = {}
        self.interaction_weights = {
            "view": 1.0,
            "click": 2.0,
            "bookmark": 3.0,
            "share": 4.0,
            "attend": 5.0,
        }

        # load or init models/assets
        self._load_or_init_assets()

        # pruning: run once on init to enforce weekly retention
        self.prune_all_users_if_needed()

        # misc
        self.scaler = StandardScaler()
        self._interaction_counter = 0
        print("✅ ExploreItAI ready — DB:", DB_PATH, " Models:", MODEL_DIR)

    # ---------------------------- DB ----------------------------
    def _setup_db_tables(self):
        c = self.conn.cursor()
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                age INTEGER,
                gender TEXT,
                initial_interests TEXT,
                created_at TIMESTAMP,
                total_interactions INTEGER DEFAULT 0
            )
            """
        )
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS user_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                event_id TEXT,
                interaction_type TEXT,
                duration INTEGER,
                timestamp TIMESTAMP,
                event_category TEXT,
                satisfaction_rating INTEGER
            )
            """
        )
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                search_query TEXT,
                results_clicked TEXT,
                timestamp TIMESTAMP,
                search_success BOOLEAN
            )
            """
        )
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS model_metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            )
            """
        )
        # ensure retrain meta exists
        c.execute("INSERT OR IGNORE INTO model_metadata (key, value) VALUES (?, ?)", ("interactions_since_retrain", "0"))
        c.execute("INSERT OR IGNORE INTO model_metadata (key, value) VALUES (?, ?)", ("last_retrain_at", "1970-01-01T00:00:00"))
        self.conn.commit()

    # ---------------------------- Assets (models/events) ----------------------------
    def _load_or_init_assets(self):
        print("📂 Looking for models in", MODEL_DIR)
        # Load if exist
        if os.path.exists(MODEL_PATH) and os.path.exists(VECT_PATH) and os.path.exists(KMEANS_PATH):
            try:
                self.satisfaction_model = joblib.load(MODEL_PATH)
                self.vectorizer = joblib.load(VECT_PATH)
                self.kmeans = joblib.load(KMEANS_PATH)
                self._kmeans_fitted = True
                print("📂 Models loaded from disk.")
                return
            except Exception as e:
                print("⚠ Failed to load models (will retrain initial):", e)

        # Initialize and train synthetic baseline
        print("⚠ Models not found or broken. Training initial synthetic models...")
        self.satisfaction_model = XGBClassifier(
            n_estimators=100, 
            random_state=42, 
            eval_metric="logloss",
            verbosity=0  # Reduce XGBoost output
        )
        self.vectorizer = TfidfVectorizer(max_features=2000, stop_words="english")
        self.kmeans = MiniBatchKMeans(n_clusters=self.N_CLUSTERS, random_state=42, batch_size=256)
        self._kmeans_fitted = False
        self.train_initial_models()

    def save_models(self):
        try:
            joblib.dump(self.satisfaction_model, MODEL_PATH)
            joblib.dump(self.vectorizer, VECT_PATH)
            joblib.dump(self.kmeans, KMEANS_PATH)
            print("💾 Models saved to", MODEL_DIR)
        except Exception as e:
            print("⚠ Error saving models:", e)

    def persist_events(self):
        # optional: persist events to disk for stable recommendations
        try:
            ev_path = os.path.join(MODEL_DIR, "events_data.pkl")
            self.events_data.to_pickle(ev_path)
            print("💾 Events persisted to", ev_path)
        except Exception as e:
            print("⚠ Error persisting events:", e)

    # ---------------------------- Synthetic initial training ----------------------------
    def generate_sample_events(self, n=200):
        categories = [
            "Adventure Sports", "Cultural Heritage", "Music Festivals", "Food & Dining",
            "Art Exhibitions", "Beach Activities", "Mountain Hiking", "Historical Tours",
            "Wildlife Safari", "Photography Workshops", "Spiritual Retreats", "Wine Tasting",
            "Water Sports", "City Walking Tours", "Night Markets", "Local Festivals"
        ]
        events = []
        for i in range(n):
            cat = np.random.choice(categories)
            events.append({
                "event_id": f"event_{i:04d}",
                "name": f"{cat} Experience {i}",
                "category": cat,
                "description": f"Amazing {cat.lower()} experience with local guides",
                "location": f"Location {i%20}",
                "price": int(np.random.randint(20, 200)),
                "rating": float(np.round(np.random.uniform(3.5, 5.0), 2)),
                "popularity_score": float(np.round(np.random.uniform(0.05, 1.0), 3)),
                "created_at": datetime.utcnow().isoformat(),
            })
        return pd.DataFrame(events)

    def train_initial_models(self):
        """Train a synthetic initial satisfaction model so pipeline runs quickly"""
        try:
            # Generate balanced synthetic data with full range 1-5 satisfaction scores
            sample_data = []
            for satisfaction_level in range(1, 6):  # Ensure all 5 satisfaction levels
                for _ in range(240):  # 240 samples per level = 1200 total
                    age = np.random.randint(18, 70)
                    # Base accuracy on satisfaction level with some noise
                    base_acc = 50 + (satisfaction_level - 1) * 10
                    acc = np.clip(np.random.normal(base_acc, 10), 30, 100)
                    # Base engagement on satisfaction with noise
                    base_engage = 0.2 + (satisfaction_level - 1) * 0.2
                    engage = np.clip(np.random.normal(base_engage, 0.1), 0.05, 1.0)
                    
                    sample_data.append([age, acc, engage, satisfaction_level])
            
            df = pd.DataFrame(sample_data, columns=["age", "rec_accuracy", "engagement", "satisfaction"])
            X = df[["age", "rec_accuracy", "engagement"]]
            y = df["satisfaction"] - 1  # Map 1-5 to 0-4 for XGBClassifier
            
            # Verify we have all classes
            unique_classes = sorted(y.unique())
            print(f"Training satisfaction model with classes: {unique_classes}")
            
            self.satisfaction_model.fit(X, y)
            
            # Fit vectorizer on events
            event_texts = (
                self.events_data["name"].fillna("") + " " + 
                self.events_data["category"].fillna("") + " " + 
                self.events_data["description"].fillna("")
            ).values
            self.vectorizer.fit(event_texts)
            
            # Fit KMeans on synthetic user feature vectors
            user_features = []
            for _ in range(100):  # Generate synthetic user features
                age = np.random.randint(18, 70)
                avg_satisfaction = np.random.uniform(1, 5)
                # Add category interaction counts (8 features for top categories)
                cat_interactions = np.random.poisson(2, 8)  # Poisson distribution for counts
                features = np.array([age, avg_satisfaction] + list(cat_interactions), dtype=float)
                # Normalize features
                features = (features - features.mean()) / (features.std() + 1e-6)
                user_features.append(features)
            
            user_features = np.vstack(user_features)
            self.kmeans.fit(user_features)
            self._kmeans_fitted = True
            
            # Save all artifacts
            self.save_models()
            print("✅ Initial models trained & saved.")
            
        except Exception as e:
            print(f"⚠ Error training initial models: {e}")
            # Fallback to basic initialization
            self._kmeans_fitted = False

    # ---------------------------- Weekly pruning (rolling 1-week memory) ----------------------------
    def prune_weekly_for_user(self, user_id):
        """
        Policy (executed on Sundays):
          - Keep interactions from:
              - current Sunday (today if it's Sunday)
              - previous Sunday (today - 7 days)
          - Delete interactions from Mon-Sat of previous week
          - Delete any interactions older than previous Sunday (older than 7 days)
        This keeps a small Sunday 'seed' and avoids unbounded growth.
        """
        try:
            today = datetime.utcnow()
            if today.weekday() != 6:  # only run delete routine on Sunday (weekday: Mon=0 ... Sun=6)
                return

            today_date = today.date()
            prev_sunday_date = (today_date - timedelta(days=7))

            cur = self.conn.cursor()
            # Delete mon-sat of previous week (dates >= prev_sunday_date +1 and < today)
            # sqlite: use date(timestamp) comparison
            cur.execute(
                """
                DELETE FROM user_interactions
                WHERE user_id = ?
                  AND date(timestamp) >= ?
                  AND date(timestamp) < ?
                  AND strftime('%w', timestamp) != '0'
                """,
                (user_id, prev_sunday_date.isoformat(), today_date.isoformat()),
            )
            # Delete any interactions older (strictly) than prev_sunday_date
            cur.execute(
                """
                DELETE FROM user_interactions
                WHERE user_id = ?
                  AND date(timestamp) < ?
                """,
                (user_id, prev_sunday_date.isoformat()),
            )
            self.conn.commit()
            print(f"🗑 Pruned old interactions for {user_id} — kept Sundays: {prev_sunday_date} and {today_date}")
        except Exception as e:
            print(f"⚠ Error pruning for user {user_id}: {e}")

    def prune_all_users_if_needed(self):
        """
        Run weekly pruning across all users. This is called at init so periodic restarts will enforce retention.
        In normal operation, prune_weekly_for_user is also invoked after interactions/onboarding if today is Sunday.
        """
        try:
            today = datetime.utcnow()
            if today.weekday() != 6:
                return
            cur = self.conn.cursor()
            cur.execute("SELECT user_id FROM user_profiles")
            users = [r[0] for r in cur.fetchall()]
            for u in users:
                try:
                    self.prune_weekly_for_user(u)
                except Exception as e:
                    print("⚠ prune failed for", u, e)
        except Exception as e:
            print("⚠ Error in prune_all_users_if_needed:", e)

    # ---------------------------- Onboarding & user profile ----------------------------
    def onboard_new_user(self, user_id, age, gender="unknown", preferences=None):
        try:
            if preferences is None:
                available_categories = self.events_data['category'].unique()
                preferences = list(np.random.choice(available_categories, 
                                                  min(3, len(available_categories)), 
                                                  replace=False))
            
            cursor = self.conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO user_profiles (user_id, age, gender, initial_interests, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, age, gender, json.dumps(preferences), datetime.utcnow().isoformat()),
            )
            self.conn.commit()
            
            # ephemeral profile
            self.user_profiles[user_id] = {
                "age": age,
                "gender": gender,
                "interests": preferences,
                "interaction_history": [],
                "search_patterns": {},
                "preference_weights": {pref: 1.0 for pref in preferences},
                "last_updated": datetime.utcnow(),
                "cluster": None,
            }
            
            # If it's Sunday, prune this user's storage immediately (keeps saved Sunday seed)
            if datetime.utcnow().weekday() == 6:
                self.prune_weekly_for_user(user_id)
                
            print(f"✅ Onboarded {user_id} with preferences: {preferences}")
            return self.get_recommendations(user_id, bootstrap=True)
            
        except Exception as e:
            print(f"⚠ Error onboarding user {user_id}: {e}")
            return []

    # ---------------------------- Interaction tracking & auto-retrain ----------------------------
    def track_user_interaction(self, user_id, event_id, interaction_type, duration=None, satisfaction=None):
        try:
            # if not onboarded in memory, try load summary
            if user_id not in self.user_profiles:
                cur = self.conn.cursor()
                cur.execute("SELECT age, initial_interests FROM user_profiles WHERE user_id = ?", (user_id,))
                r = cur.fetchone()
                if r:
                    age, initial_interests = r
                    try:
                        interests = json.loads(initial_interests) if initial_interests else []
                    except (json.JSONDecodeError, TypeError):
                        interests = []
                    
                    self.user_profiles[user_id] = {
                        "age": age,
                        "interests": interests,
                        "interaction_history": [],
                        "search_patterns": {},
                        "preference_weights": {},
                        "last_updated": datetime.utcnow(),
                        "cluster": None,
                    }
                else:
                    print(f"❌ Error: User {user_id} not found (call onboard first).")
                    return

            # validate event
            event_row = self.events_data[self.events_data["event_id"] == event_id]
            if event_row.empty:
                print(f"❌ Error: Event {event_id} not found")
                return
            event_category = str(event_row.iloc[0]["category"])

            # predict satisfaction if not provided and duration available
            if satisfaction is None and duration is not None:
                profile = self.user_profiles[user_id]
                acc = self.calculate_recommendation_accuracy(user_id, event_category)
                engage = min(duration / 300.0, 1.0)
                sat_pred = self.predict_satisfaction(profile.get("age", 30), acc, engage)
                satisfaction = int(round(min(5, max(1, sat_pred))))
            elif satisfaction is None:
                satisfaction = 3

            # insert into DB
            cur = self.conn.cursor()
            cur.execute(
                """
                INSERT INTO user_interactions (user_id, event_id, interaction_type, duration, timestamp, event_category, satisfaction_rating)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, event_id, interaction_type, duration, datetime.utcnow().isoformat(), event_category, int(satisfaction)),
            )
            cur.execute("UPDATE user_profiles SET total_interactions = total_interactions + 1 WHERE user_id = ?", (user_id,))
            self.conn.commit()

            # update ephemeral profile
            self.update_user_preferences(user_id, event_category, interaction_type, duration, satisfaction)
            print(f"📈 Tracked: {user_id} {interaction_type} {event_id} (sat={satisfaction})")

            # increment meta-counter and maybe retrain
            interactions_since = int(self._get_meta("interactions_since_retrain") or 0) + 1
            self._set_meta("interactions_since_retrain", interactions_since)
            if interactions_since >= self.AUTO_RETRAIN_THRESHOLD:
                print("🔔 Auto retrain threshold reached — retraining models now...")
                try:
                    self.retrain_models_from_db()
                except Exception as e:
                    print("⚠ Retrain failed:", e)
                finally:
                    self._set_meta("interactions_since_retrain", 0)

            # weekly prune if today is Sunday (keeps it cheap on other days)
            if datetime.utcnow().weekday() == 6:
                try:
                    self.prune_weekly_for_user(user_id)
                except Exception as e:
                    print("⚠ Weekly prune failed:", e)

        except Exception as e:
            print(f"⚠ Error tracking interaction for {user_id}: {e}")

    # ---------------------------- Preferences / decay ----------------------------
    def calculate_recommendation_accuracy(self, user_id, event_category):
        try:
            profile = self.user_profiles.get(user_id, {})
            history = profile.get("interaction_history", [])
            relevant = [i for i in history if i.get("category") == event_category]
            if not relevant:
                return 60.0
            avg_satisfaction = np.mean([i.get("satisfaction", 3) for i in relevant if i.get("satisfaction")])
            return 60.0 + (avg_satisfaction - 3.0) * 10.0
        except Exception:
            return 60.0

    def update_user_preferences(self, user_id, event_category, interaction_type, duration, satisfaction):
        try:
            user_profile = self.user_profiles[user_id]
            base_score = self.interaction_weights.get(interaction_type, 1.0)
            duration_bonus = min(duration / 300.0, 2.0) if duration else 1.0
            sat_bonus = (satisfaction / 5.0) if satisfaction else 1.0
            interaction_score = base_score * duration_bonus * sat_bonus

            pw = user_profile.setdefault("preference_weights", {})
            pw[event_category] = pw.get(event_category, 0.1) + interaction_score * 0.12

            user_profile.setdefault("interaction_history", []).append(
                {
                    "category": event_category,
                    "type": interaction_type,
                    "score": interaction_score,
                    "satisfaction": satisfaction,
                    "timestamp": datetime.utcnow(),
                }
            )
            user_profile["interaction_history"] = user_profile["interaction_history"][-200:]
            user_profile["last_updated"] = datetime.utcnow()

            # decay
            self.apply_preference_decay(user_id)
        except Exception as e:
            print(f"⚠ Error updating preferences for {user_id}: {e}")

    def apply_preference_decay(self, user_id):
        try:
            user_profile = self.user_profiles[user_id]
            for category in list(user_profile.get("preference_weights", {})):
                user_profile["preference_weights"][category] *= 0.96
                if user_profile["preference_weights"][category] < 0.05:
                    user_profile["preference_weights"][category] = 0.05
        except Exception as e:
            print(f"⚠ Error applying preference decay for {user_id}: {e}")

    # ---------------------------- Search ----------------------------
    def process_search_query(self, user_id, query, clicked_results=None):
        try:
            cur = self.conn.cursor()
            cur.execute(
                """
                INSERT INTO search_history (user_id, search_query, results_clicked, timestamp, search_success)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, query, json.dumps(clicked_results) if clicked_results else None, datetime.utcnow().isoformat(), bool(clicked_results)),
            )
            self.conn.commit()

            if user_id in self.user_profiles:
                self.update_search_patterns(user_id, query, self.extract_search_intent(query), clicked_results)

            return self.generate_search_results(query, user_id)
        except Exception as e:
            print(f"⚠ Error processing search query for {user_id}: {e}")
            return []

    def extract_search_intent(self, query):
        try:
            q = query.lower()
            category_keywords = {
                "Adventure Sports": ["adventure", "sports", "extreme", "thrill", "climb"],
                "Cultural Heritage": ["culture", "heritage", "museum", "history"],
                "Music Festivals": ["music", "band", "festival", "concert"],
                "Food & Dining": ["food", "restaurant", "cuisine", "dining"],
                "Art Exhibitions": ["art", "gallery", "painting", "exhibit"],
                "Beach Activities": ["beach", "ocean", "swim", "surf"],
                "Mountain Hiking": ["mountain", "hike", "trek", "trail"],
                "Historical Tours": ["historical", "tour", "monument", "castle"],
            }
            return [cat for cat, keys in category_keywords.items() if any(k in q for k in keys)]
        except Exception:
            return []

    def update_search_patterns(self, user_id, query, intent, clicked_results):
        try:
            profile = self.user_profiles[user_id]
            for token in query.lower().split():
                profile["search_patterns"][token] = profile["search_patterns"].get(token, 0) + 1
            if clicked_results and intent:
                for cat in intent:
                    profile.setdefault("preference_weights", {})[cat] = profile["preference_weights"].get(cat, 0.1) + 0.2
        except Exception as e:
            print(f"⚠ Error updating search patterns for {user_id}: {e}")

    def generate_search_results(self, query, user_id, topk=10):
        try:
            if not query:
                return []
            user_prefs = self.user_profiles.get(user_id, {}).get("preference_weights", {})
            event_texts = (
                self.events_data["name"].fillna("") + " " + 
                self.events_data["category"].fillna("") + " " + 
                self.events_data["description"].fillna("")
            ).values
            
            try:
                tfidf_matrix = self.vectorizer.transform(event_texts)
            except Exception:
                self.vectorizer.fit(event_texts)
                tfidf_matrix = self.vectorizer.transform(event_texts)
                self.save_models()
            
            qvec = self.vectorizer.transform([query.lower()])
            sims = cosine_similarity(qvec, tfidf_matrix).flatten()
            matches = []
            
            for idx, event in self.events_data.iterrows():
                score = float(sims[idx] * 3)
                name = str(event["name"]).lower()
                cat = str(event["category"]).lower()
                desc = str(event["description"]).lower()
                
                if query.lower() in name:
                    score += 3
                if query.lower() in cat:
                    score += 2
                if query.lower() in desc:
                    score += 1
                if event["category"] in user_prefs:
                    score *= (1 + user_prefs[event["category"]])
                    
                if score > 0:
                    matches.append({"event": event, "relevance_score": score})
                    
            matches = sorted(matches, key=lambda x: x["relevance_score"], reverse=True)[:topk]
            return matches
        except Exception as e:
            print(f"⚠ Error generating search results: {e}")
            return []

    # ---------------------------- Recommendation core ----------------------------
    def get_recommendations(self, user_id, num_recommendations=10, bootstrap=False):
        try:
            if user_id not in self.user_profiles:
                print(f"❌ Error: User {user_id} not found")
                return []
                
            # On Sundays ensure pruning (cheap check)
            if datetime.utcnow().weekday() == 6:
                try:
                    self.prune_weekly_for_user(user_id)
                except Exception:
                    pass

            profile = self.user_profiles[user_id]
            weights = profile.get("preference_weights", {})
            cluster = profile.get("cluster")

            event_scores = []
            for _, event in self.events_data.iterrows():
                score = self.calculate_event_score(event, weights, profile, bootstrap)
                event_scores.append({"event": event, "score": score})

            # trending injection
            trending_map = self._compute_trending_scores()
            for item in event_scores:
                ev_id = item["event"]["event_id"]
                item["score"] += trending_map.get(ev_id, 0.0)

            event_scores = sorted(event_scores, key=lambda x: x["score"], reverse=True)

            # Explore/exploit
            top_k = int(num_recommendations * (1.0 - self.EXPLORE_RATE))
            top_k = max(1, top_k)
            recommendations = []
            chosen_ids = set()
            
            for item in event_scores:
                if len(recommendations) >= top_k:
                    break
                recommendations.append(self._pack_event(item))
                chosen_ids.add(item["event"]["event_id"])

            # exploration candidates
            explore_candidates = []
            for ev_id, boost in sorted(trending_map.items(), key=lambda x: x[1], reverse=True):
                if ev_id not in chosen_ids:
                    row = self.events_data[self.events_data["event_id"] == ev_id]
                    if not row.empty:
                        explore_candidates.append({"event": row.iloc[0], "reason": "Trending"})
                        
            recent_cutoff = datetime.utcnow() - timedelta(days=7)
            new_events = self.events_data[pd.to_datetime(self.events_data["created_at"]) >= recent_cutoff]
            for _, row in new_events.iterrows():
                if row["event_id"] not in chosen_ids:
                    explore_candidates.append({"event": row, "reason": "New"})
                    
            i = 0
            while len(recommendations) < num_recommendations and i < len(explore_candidates):
                rec = explore_candidates[i]
                recommendations.append({
                    "event_id": rec["event"]["event_id"], 
                    "name": rec["event"]["name"], 
                    "category": rec["event"]["category"], 
                    "score": float(rec.get("event").get("popularity_score", 0.0)), 
                    "reason": rec.get("reason", "Explore")
                })
                i += 1
                
            idx = 0
            while len(recommendations) < num_recommendations and idx < len(event_scores):
                eid = event_scores[idx]["event"]["event_id"]
                if eid not in chosen_ids:
                    recommendations.append(self._pack_event(event_scores[idx]))
                    chosen_ids.add(eid)
                idx += 1
                
            print(f"🎯 Generated {len(recommendations)} recommendations for {user_id}")
            return recommendations[:num_recommendations]
        except Exception as e:
            print(f"⚠ Error getting recommendations for {user_id}: {e}")
            return []

    def calculate_event_score(self, event, weights, profile, bootstrap=False):
        try:
            base = float(event.get("popularity_score", 0.0)) * 0.35 + (float(event.get("rating", 4.0)) / 5.0) * 0.25
            pref_score = float(weights.get(event["category"], 0.1)) * 0.35
            inter_bonus = self.calculate_interaction_bonus(event, profile) if not bootstrap else 0.0
            diversity = self.calculate_diversity_factor(event, profile)
            return base + pref_score + inter_bonus + diversity
        except Exception:
            return 0.0

    def calculate_interaction_bonus(self, event, profile):
        try:
            history = profile.get("interaction_history", [])
            similar = [i for i in history if i.get("category") == event["category"]]
            if similar:
                return min(np.mean([i.get("score", 0) for i in similar]) * 0.08, 0.4)
            return 0.0
        except Exception:
            return 0.0

    def calculate_diversity_factor(self, event, profile):
        try:
            history = profile.get("interaction_history", [])[-40:]
            same = [i for i in history if i.get("category") == event["category"]]
            if len(same) > 6:
                return -0.12
            elif not same:
                return 0.07
            return 0.0
        except Exception:
            return 0.0

    def generate_recommendation_reason(self, event, weights):
        try:
            cat = event["category"]
            if weights.get(cat, 0) > 1.2:
                return f"Based on your interest in {cat}"
            if event["rating"] > 4.6:
                return f"Highly rated {cat} experience"
            if event["popularity_score"] > 0.8:
                return f"Popular {cat} activity"
            return f"Recommended {cat} experience"
        except Exception:
            return "Recommended experience"

    def _pack_event(self, item):
        try:
            evt = item["event"]
            user_weights = {}  # Default empty weights since we don't have user context here
            return {
                "event_id": evt["event_id"],
                "name": evt["name"],
                "category": evt["category"],
                "score": float(item.get("score", 0.0)),
                "reason": self.generate_recommendation_reason(evt, user_weights),
            }
        except Exception:
            return {
                "event_id": "unknown",
                "name": "Unknown Event",
                "category": "Unknown",
                "score": 0.0,
                "reason": "Recommended experience"
            }

    # ---------------------------- Trending & clusters ----------------------------
    def _compute_trending_scores(self):
        try:
            cutoff = datetime.utcnow() - timedelta(hours=self.TREND_WINDOW_HOURS)
            prev_cutoff = cutoff - timedelta(hours=self.TREND_WINDOW_HOURS)
            cur = self.conn.cursor()
            cur.execute("SELECT event_id, COUNT(*) FROM user_interactions WHERE timestamp >= ? GROUP BY event_id", (cutoff.isoformat(),))
            recent_counts = {r[0]: r[1] for r in cur.fetchall()}
            cur.execute("SELECT event_id, COUNT(*) FROM user_interactions WHERE timestamp >= ? AND timestamp < ? GROUP BY event_id", (prev_cutoff.isoformat(), cutoff.isoformat()))
            prev_counts = {r[0]: r[1] for r in cur.fetchall()}
            trending = {}
            for ev, rc in recent_counts.items():
                pc = prev_counts.get(ev, 0) + 1e-6
                growth = rc / pc
                boost = 0.0
                if growth >= self.TREND_GROWTH_THRESHOLD and rc >= 3:
                    boost = min(1.5, np.log1p(rc) * (growth - 1.0) * 0.25)
                trending[ev] = float(boost)
            return trending
        except Exception as e:
            print(f"⚠ Error computing trending scores: {e}")
            return {}

    def _user_feature_vector_for_clustering(self, user_id):
        try:
            cur = self.conn.cursor()
            cur.execute("SELECT age FROM user_profiles WHERE user_id = ?", (user_id,))
            r = cur.fetchone()
            if not r:
                return None
            age = float(r[0] or 30)
            cur.execute("SELECT event_category, COUNT(*) FROM user_interactions WHERE user_id = ? GROUP BY event_category", (user_id,))
            cat_counts = {row[0]: row[1] for row in cur.fetchall()}
            cur.execute("SELECT AVG(satisfaction_rating) FROM user_interactions WHERE user_id = ?", (user_id,))
            avg_sat = cur.fetchone()[0] or 3.0
            
            top_categories = list(self.events_data["category"].value_counts().index[:8])
            vec = [age, float(avg_sat)]
            for c in top_categories:
                vec.append(float(cat_counts.get(c, 0)))
            vec = np.array(vec, dtype=float)
            if np.all(vec == 0):
                return None
            return (vec - vec.mean()) / (vec.std() + 1e-6)
        except Exception as e:
            print(f"⚠ Error creating user feature vector for {user_id}: {e}")
            return None

    def _cluster_preference_boost(self, cluster_idx):
        boost_map = {}
        try:
            cur = self.conn.cursor()
            cur.execute("SELECT user_id FROM user_profiles")
            users = [r[0] for r in cur.fetchall()]
            cat_accum = defaultdict(int)
            total = 0
            for u in users:
                vec = self._user_feature_vector_for_clustering(u)
                if vec is None:
                    continue
                pred = int(self.kmeans.predict([vec])[0])
                if pred != cluster_idx:
                    continue
                cur.execute("SELECT event_category, COUNT(*) FROM user_interactions WHERE user_id = ? GROUP BY event_category", (u,))
                for row in cur.fetchall():
                    cat_accum[row[0]] += row[1]
                    total += row[1]
            if total > 0:
                for cat, cnt in cat_accum.items():
                    boost_map[cat] = min(0.6, float(cnt / total) * 0.6)
        except Exception as e:
            print(f"⚠ Error computing cluster preference boost: {e}")
        return boost_map

    # ---------------------------- Retrain logic ----------------------------
    def retrain_models_from_db(self):
        try:
            cur = self.conn.cursor()
            cur.execute("SELECT user_id, event_category, satisfaction_rating, duration FROM user_interactions")
            rows = cur.fetchall()
            if not rows:
                print("ℹ️ No interaction data to retrain from.")
                return
                
            X_rows = []
            y_rows = []
            for row in rows:
                user_id, _, sat, duration = row[0], row[1], row[2], row[3]
                cur.execute("SELECT age FROM user_profiles WHERE user_id = ?", (user_id,))
                r = cur.fetchone()
                age = r[0] if r else 30
                acc = float(sat) * 20.0
                engage = min((duration or 30) / 300.0, 1.0)
                X_rows.append([age, acc, engage])
                y_rows.append(max(0, min(4, int(sat) - 1)))  # Map 1-5 to 0-4
                
            X = np.array(X_rows)
            y = np.array(y_rows)
            
            if len(y) < 30:
                print("ℹ️ Not enough labeled interactions to retrain supervised model (need >=30). Skipping XGB retrain.")
            else:
                self.satisfaction_model.fit(X, y)
                joblib.dump(self.satisfaction_model, MODEL_PATH)
                print("🔄 Satisfaction model retrained and saved.")
                
            # Update vectorizer if needed
            event_texts = (
                self.events_data["name"].fillna("") + " " + 
                self.events_data["category"].fillna("") + " " + 
                self.events_data["description"].fillna("")
            ).values
            try:
                _ = self.vectorizer.transform(event_texts)
            except Exception:
                self.vectorizer.fit(event_texts)
                joblib.dump(self.vectorizer, VECT_PATH)
                print("🔄 Vectorizer fitted and saved.")
                
            # Retrain clustering
            cur.execute("SELECT user_id FROM user_profiles")
            users = [r[0] for r in cur.fetchall()]
            user_vecs = []
            user_ids = []
            for u in users:
                vec = self._user_feature_vector_for_clustering(u)
                if vec is not None:
                    user_vecs.append(vec)
                    user_ids.append(u)
                    
            if len(user_vecs) >= max(8, self.N_CLUSTERS):
                Xc = np.vstack(user_vecs)
                self.kmeans = MiniBatchKMeans(n_clusters=self.N_CLUSTERS, random_state=42, batch_size=256)
                self.kmeans.fit(Xc)
                self._kmeans_fitted = True
                joblib.dump(self.kmeans, KMEANS_PATH)
                print("🔄 KMeans segmentation retrained and saved.")
                
                # Update cluster assignments
                for i, u in enumerate(user_ids):
                    if u in self.user_profiles:
                        self.user_profiles[u]["cluster"] = int(self.kmeans.predict([user_vecs[i]])[0])
            else:
                print("ℹ️ Not enough user vectors to retrain KMeans.")
                
            self._set_meta("last_retrain_at", datetime.utcnow().isoformat())
            self._set_meta("interactions_since_retrain", "0")
            
        except Exception as e:
            print(f"⚠ Error during model retraining: {e}")

    # ---------------------------- Satisfaction prediction ----------------------------
    def predict_satisfaction(self, age, acc, engage):
        try:
            X = np.array([[age, acc, engage]])
            pred = int(self.satisfaction_model.predict(X)[0]) + 1  # Map 0-4 back to 1-5
            return max(1, min(5, pred))
        except Exception:
            return int(min(5, max(1, 3 + (acc - 60) / 20 + engage)))

    # ---------------------------- Analytics & Helpers ----------------------------
    def get_user_analytics(self, user_id):
        try:
            if user_id not in self.user_profiles:
                print(f"❌ Error: User {user_id} not found")
                return None
                
            analytics = {}
            cur = self.conn.cursor()
            cur.execute("SELECT COUNT(*) FROM user_interactions WHERE user_id=?", (user_id,))
            analytics["total_interactions"] = cur.fetchone()[0]
            
            cur.execute(
                """
                SELECT event_category, COUNT(*) as freq 
                FROM user_interactions 
                WHERE user_id=? 
                GROUP BY event_category 
                ORDER BY freq DESC 
                LIMIT 3
                """,
                (user_id,),
            )
            analytics["top_categories"] = [row[0] for row in cur.fetchall()]
            
            cur.execute(
                """
                SELECT interaction_type, COUNT(*), AVG(duration) 
                FROM user_interactions 
                WHERE user_id=? 
                GROUP BY interaction_type
                """,
                (user_id,),
            )
            analytics["interaction_types"] = {
                row[0]: {"count": row[1], "avg_duration": round(row[2] or 0, 2)} 
                for row in cur.fetchall()
            }
            
            cur.execute(
                """
                SELECT COUNT(*), SUM(CASE WHEN search_success THEN 1 ELSE 0 END) 
                FROM search_history WHERE user_id=? 
                """,
                (user_id,),
            )
            total_searches, successful = cur.fetchone()
            analytics["search_stats"] = {
                "total_searches": total_searches,
                "successful_searches": successful or 0,
                "success_rate": round((successful / total_searches * 100), 2) if total_searches else 0
            }
            
            cur.execute(
                """
                SELECT search_query 
                FROM search_history 
                WHERE user_id=? 
                ORDER BY timestamp DESC 
                LIMIT 5
                """,
                (user_id,),
            )
            analytics["recent_searches"] = [row[0] for row in cur.fetchall()]
            
            profile = self.user_profiles[user_id]
            analytics["profile_age_days"] = (datetime.utcnow() - profile["last_updated"]).days
            print(f"📊 Analytics generated for {user_id}")
            return analytics
            
        except Exception as e:
            print(f"⚠ Error generating analytics for {user_id}: {e}")
            return None

    # ---------------------------- Metadata helpers ----------------------------
    def _get_meta(self, key):
        try:
            cur = self.conn.cursor()
            cur.execute("SELECT value FROM model_metadata WHERE key = ?", (key,))
            r = cur.fetchone()
            return r[0] if r else None
        except Exception:
            return None

    def _set_meta(self, key, value):
        try:
            cur = self.conn.cursor()
            cur.execute("INSERT OR REPLACE INTO model_metadata (key, value) VALUES (?, ?)", (key, str(value)))
            self.conn.commit()
        except Exception as e:
            print(f"⚠ Error setting metadata {key}: {e}")

    # ---------------------------- Admin / dev helpers ----------------------------
    def force_retrain(self):
        print("🔧 Manual retrain triggered.")
        self.retrain_models_from_db()

    def reset_models(self):
        try:
            for p in [MODEL_PATH, VECT_PATH, KMEANS_PATH]:
                if os.path.exists(p):
                    os.remove(p)
            ev_path = os.path.join(MODEL_DIR, "events_data.pkl")
            if os.path.exists(ev_path):
                os.remove(ev_path)
            self._load_or_init_assets()
            print("🧹 Models & events reset (dev only).")
        except Exception as e:
            print(f"⚠ Error resetting models: {e}")

    def __del__(self):
        """Cleanup database connection"""
        try:
            if hasattr(self, 'conn'):
                self.conn.close()
        except Exception:
            pass


# ---------------------------- Simple self-test if run directly ----------------------------
def test_enhanced_system():
    print("\n🧪 Running exploreit_ai self-test...\n")
    try:
        ai = ExploreItAI()
        uid = "user_demo_001"
        
        # Test onboarding
        recs = ai.onboard_new_user(uid, 28)
        print(f"✅ Onboarded user, got {len(recs)} initial recommendations")
        
        # Test interactions
        if len(ai.events_data) > 0:
            ai.track_user_interaction(uid, ai.events_data.iloc[5]["event_id"], "click", duration=40, satisfaction=4)
            ai.track_user_interaction(uid, ai.events_data.iloc[7]["event_id"], "view", duration=12)
            ai.track_user_interaction(uid, ai.events_data.iloc[12]["event_id"], "bookmark", duration=60, satisfaction=5)
            print("✅ Tracked sample interactions")
        
        # Test search
        if len(ai.events_data) > 20:
            search_results = ai.process_search_query(uid, "mountain hiking", [ai.events_data.iloc[20]["event_id"]])
            print(f"✅ Search completed, got {len(search_results)} results")
        
        # Test recommendations
        recs = ai.get_recommendations(uid, num_recommendations=6)
        print(f"\n📋 Final recommendations for {uid}:")
        for i, r in enumerate(recs, 1):
            print(f"{i}. {r['name']} ({r['category']}) — {r.get('reason', 'N/A')}")
        
        # Test analytics
        analytics = ai.get_user_analytics(uid)
        if analytics:
            print(f"✅ Analytics generated: {analytics['total_interactions']} interactions")
            
        print("\n✅ Self-test completed successfully.\n")
        
    except Exception as e:
        print(f"❌ Self-test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_enhanced_system()