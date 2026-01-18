from flask import Flask, request, jsonify, Response
from pymongo import MongoClient
from bson import ObjectId
from flask_cors import CORS
from datetime import datetime
from sentence_transformers import SentenceTransformer
from config import Config

import numpy as np
import faiss
import jwt
import logging

log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

SECRET_KEY = Config.SECRET_KEY
ISSUER = Config.JWT_ISSUER
AUDIENCE = Config.JWT_AUDIENCE

client = MongoClient("mongodb://localhost:27017/")
db = client["WebVOD"]

videos_collection = db["Videos"]
users_collection = db["Users"]
likes_collection = db["Likes"]
history_collection = db["WatchingHistoryElements"]

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": ["http://localhost:3000"]}})

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", cache_folder="./model")

video_faiss_index = faiss.read_index("video_faiss_index.bin")
user_faiss_index = faiss.read_index("user_faiss_index.bin")


def build_video_context(video_data):
    tags_str = ", ".join(video_data.get("Tags", [])) if isinstance(video_data.get("Tags"), list) else ""

    return (
        str(video_data.get("Title", "")) + "; " +
        str(video_data.get("Description", "")) + "; " +
        str(tags_str) + "; " +
        str(video_data.get("Category", "")) + "; " +
        str(video_data.get("AuthorLogin", ""))
    )


def map_authors(video_docs):
    author_ids = list({v["AuthorId"] for v in video_docs})
    authors = {str(u["_id"]): u for u in users_collection.find({"_id": {"$in": author_ids}}, {"Login": 1})}

    return authors


def map_videos(videos, authors, top_ids, similarities):
    result = []

    for vid in videos:
        vid_id = str(vid["_id"])
        author = authors.get(str(vid["AuthorId"]), {})
        upload_date = vid.get("UploadDate")
        upload_date_str = upload_date.isoformat() + "Z" if isinstance(upload_date, datetime) else None

        result.append({
            "id": vid_id,
            "title": vid.get("Title"),
            "thumbnailPath": vid.get("ThumbnailPath"),
            "uploadDate": upload_date_str,
            "viewsCount": vid.get("ViewsCount"),
            "duration": vid.get("Duration"),
            "authorLogin": author.get("Login"),
            "similarity": similarities[top_ids.index(vid_id)]
        })

    return sorted(result, key=lambda x: x["similarity"], reverse=True)


def update_embedding_in_db(collection, doc_id, embedding, faiss_index):
    collection.update_one(
        {"_id": ObjectId(doc_id)},
        {"$set": {"Embedding": embedding.tolist(), "FaissIndex": int(faiss_index)}}
    )


def persist_movie_index():
    faiss.write_index(video_faiss_index, "video_faiss_index.bin")


def persist_user_index():
    faiss.write_index(user_faiss_index, "user_faiss_index.bin")


def get_next_faiss_index(seq_name):
    counter = db["Counters"].find_one_and_update(
        {"_id": seq_name},
        {"$inc": {"value": 1}},
        upsert=True,
        return_document=True
    )

    return int(counter["value"])


# Filmy podobne do aktualnie oglądanego
@app.route("/similar-videos", methods=["GET"])
def similar_videos():
    video_id = request.args.get("id")
    n = request.args.get("n", default=15, type=int)

    if not video_id:
        return jsonify({"message": "Brak id filmu."}), 400

    video_doc = videos_collection.find_one({"_id": ObjectId(video_id)})
    if not video_doc or video_doc.get("Status") != "PUBLISHED":
        return jsonify({"message": "Film nie istnieje."}), 404

    idx = video_doc.get("FaissIndex")

    vector = np.array(video_doc["Embedding"], dtype=np.float32).reshape(1, -1)

    D, I = video_faiss_index.search(vector, n + 1)
    valid = [
        (int(i), float(sim))
        for i, sim in zip(I[0], D[0])
        if i != -1 and i != idx and sim > 0.0
    ]

    if not valid:
        return jsonify([])

    valid_indices, similarities = zip(*valid)
    sim_map = {idx: sim for idx, sim in valid}

    videos = list(videos_collection.find({"FaissIndex": {"$in": list(valid_indices)}}))
    video_map = {int(v["FaissIndex"]): v for v in videos if "FaissIndex" in v}

    ordered_videos = [video_map[idx] for idx in valid_indices if idx in video_map]
    ordered_similarities = [sim_map[idx] for idx in valid_indices if idx in video_map]

    authors = map_authors(ordered_videos)
    top_ids = [str(v["_id"]) for v in ordered_videos]

    return jsonify(map_videos(ordered_videos, authors, top_ids, ordered_similarities))


# Rekomendacje
@app.route("/recommend", methods=["GET"])
def recommend():
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        return Response(status=401)

    token = auth_header.split(" ")[1]
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"], audience=AUDIENCE, issuer=ISSUER)
        login = payload.get("sub")
    except Exception:
        return Response(status=401)

    user = users_collection.find_one({"Login": login})
    if not user:
        return Response(status=401)

    user_id = user["_id"]

    liked_cursor = list(likes_collection.find(
        {"UserId": user_id},
        {"VideoId": 1}
    ).sort("LikedAt", -1).limit(30))

    watched_cursor = list(history_collection.find(
        {"ViewerId": user_id},
        {"VideoId": 1}
    ).sort("ViewedAt", -1).limit(30))

    liked_video_ids = [str(l["VideoId"]) for l in liked_cursor]
    watched_video_ids = [str(h["VideoId"]) for h in watched_cursor if str(h["VideoId"]) not in liked_video_ids]

    all_video_ids = list(set(liked_video_ids + watched_video_ids))
    if not all_video_ids:
        return jsonify([])

    video_docs = list(videos_collection.find(
        {"_id": {"$in": [ObjectId(v) for v in all_video_ids]}},
        {"Embedding": 1}
    ))

    if not video_docs:
        return jsonify([])

    vectors = []
    weights = []

    for doc in video_docs:
        vid = str(doc["_id"])
        if "Embedding" not in doc:
            continue
        weight = 2.0 if vid in liked_video_ids else 1.0
        vectors.append(np.array(doc["Embedding"], dtype=np.float32))
        weights.append(weight)

    if not vectors:
        return jsonify([])

    vectors = np.vstack(vectors)
    weights = np.array(weights).reshape(-1, 1)
    user_vec = np.sum(vectors * weights, axis=0) / np.sum(weights)
    user_vec = user_vec.reshape(1, -1).astype("float32")

    n = request.args.get("n", default=20, type=int)

    D, I = video_faiss_index.search(user_vec, n + len(all_video_ids))

    faiss_indices = [int(idx) for idx in I[0] if idx != -1]
    faiss_docs = list(videos_collection.find(
        {"FaissIndex": {"$in": faiss_indices}},
        {"_id": 1, "FaissIndex": 1, "AuthorId": 1, "Title": 1, "ThumbnailPath": 1,
         "UploadDate": 1, "ViewsCount": 1, "Duration": 1}
    ))
    faiss_map = {v["FaissIndex"]: v for v in faiss_docs}

    valid = []
    for idx, sim in zip(I[0], D[0]):
        if idx == -1 or sim <= 0:
            continue
        doc_id = str(faiss_map.get(int(idx), {}).get("_id"))
        if not doc_id or doc_id in all_video_ids:
            continue
        valid.append((int(idx), float(sim)))

    if not valid:
        return jsonify([])

    valid = valid[:n]
    valid_indices, similarities = zip(*valid)
    sim_map = {idx: sim for idx, sim in valid}

    ordered_videos = [faiss_map[idx] for idx in valid_indices if idx in faiss_map]
    ordered_similarities = [sim_map[idx] for idx in valid_indices if idx in faiss_map]

    authors = map_authors(ordered_videos)
    top_ids = [str(v["_id"]) for v in ordered_videos]

    return jsonify(map_videos(ordered_videos, authors, top_ids, ordered_similarities))


# Wyszukiwanie filmów
@app.route("/search-videos", methods=["GET"])
def search_videos():
    query = request.args.get("query")
    n = request.args.get("n", default=30, type=int)
    if not query:
        return jsonify({"message": "Podaj hasło wyszukiwania."}), 400

    query_vector = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    D, I = video_faiss_index.search(query_vector, n)
    valid = [(int(i), float(sim)) for i, sim in zip(I[0], D[0]) if i != -1 and sim > 0.0]

    if not valid:
        return jsonify([])

    valid_indices, similarities = zip(*valid)
    sim_map = {idx: sim for idx, sim in valid}

    videos = list(videos_collection.find({"FaissIndex": {"$in": list(valid_indices)}}))
    video_map = {int(v["FaissIndex"]): v for v in videos if "FaissIndex" in v}

    ordered_videos = [video_map[idx] for idx in valid_indices if idx in video_map]
    ordered_similarities = [sim_map[idx] for idx in valid_indices if idx in video_map]
    authors = map_authors(ordered_videos)
    top_ids = [str(v["_id"]) for v in ordered_videos]

    return jsonify(map_videos(ordered_videos, authors, top_ids, ordered_similarities))


# Wyszukiwanie kanałów
@app.route("/search-channels", methods=["GET"])
def search_channels():
    query = request.args.get("query")
    n = request.args.get("n", default=10, type=int)
    if not query:
        return jsonify({"message": "Podaj hasło wyszukiwania."}), 400

    query_vector = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    D, I = user_faiss_index.search(query_vector, n)
    valid = [(int(i), float(sim)) for i, sim in zip(I[0], D[0]) if i != -1 and sim > 0.4]

    if not valid:
        return jsonify([])

    valid_indices, similarities = zip(*valid)

    sim_map = {idx: sim for idx, sim in valid}

    users = list(users_collection.find({"FaissIndex": {"$in": list(valid_indices)}}))
    user_map = {int(u["FaissIndex"]): u for u in users if "FaissIndex" in u}

    ordered_users = [user_map[idx] for idx in valid_indices if idx in user_map]
    ordered_similarities = [sim_map[idx] for idx in valid_indices if idx in user_map]
    top_ids = [str(u["_id"]) for u in ordered_users]

    result = []
    for user in ordered_users:
        user_id = str(user["_id"])
        result.append({
            "login": user["Login"],
            "description": user.get("Description"),
            "imageUrl": user.get("ImageUrl"),
            "similarity": ordered_similarities[top_ids.index(user_id)]
        })

    return jsonify(sorted(result, key=lambda x: x["similarity"], reverse=True))


# Dodanie użytkownika
@app.route("/add-channel", methods=["POST"])
def add_channel():
    user_data = request.get_json()
    user_id = str(user_data["Id"])

    user_doc = users_collection.find_one({"_id": ObjectId(user_id)})
    if not user_doc:
        return jsonify({"message": "Użytkownik nie istnieje."}), 404

    if user_doc.get("Embedding") or user_doc.get("FaissIndex"):
        return jsonify({"message": "Użytkownik został już zapisany"}), 400

    login = user_data["Login"]
    vector = model.encode([login], convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    new_idx = get_next_faiss_index("user_faiss_seq")
    user_faiss_index.add_with_ids(vector, np.array([new_idx], dtype=np.int64))
    update_embedding_in_db(users_collection, user_id, vector[0], new_idx)
    persist_user_index()

    return {"status": "success", "user_id": user_id}, 200


# Dodanie filmu
@app.route("/add-video", methods=["POST"])
def add_video():
    video_data = request.get_json()
    video_id = str(video_data["Id"])

    video_doc = videos_collection.find_one({"_id": ObjectId(video_id)})
    if not video_doc or video_doc.get("Status") != "PUBLISHED":
        return jsonify({"message": "Film nie istnieje lub nie można go zapisać."}), 404

    if video_doc.get("Embedding") or video_doc.get("FaissIndex"):
        return jsonify({"message": "Film został już zapisany"}), 400

    context = build_video_context(video_data)
    vector = model.encode([context], convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    new_idx = get_next_faiss_index("video_faiss_seq")
    video_faiss_index.add_with_ids(vector, np.array([new_idx], dtype=np.int64))
    update_embedding_in_db(videos_collection, video_id, vector[0], new_idx)
    persist_movie_index()

    return {"status": "success", "video_id": video_id}, 200


# Aktualizacja filmu
@app.route("/update-video", methods=["PUT"])
def update_video():
    video_id = request.args.get("id")
    if not video_id:
        return jsonify({"message": "Podaj id filmu."}), 400

    video_doc = videos_collection.find_one({"_id": ObjectId(video_id)})
    if not video_doc or video_doc.get("Status") != "PUBLISHED":
        return jsonify({"message": "Film nie istnieje lub nie można zaktualizować."}), 404

    video_data = request.get_json()
    context = build_video_context(video_data)
    vector = model.encode([context], convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    idx = video_doc.get("FaissIndex")
    if idx is None:
        return jsonify({"message": "Nie można dokończyć aktualizacji filmu."}), 500

    video_faiss_index.remove_ids(np.array([idx], dtype=np.int64))
    video_faiss_index.add_with_ids(vector, np.array([idx], dtype=np.int64))
    update_embedding_in_db(videos_collection, video_id, vector[0], idx)
    persist_movie_index()

    return jsonify({"status": "updated", "video_id": video_id}), 200


# Usuwanie filmu
@app.route("/delete-video", methods=["DELETE"])
def delete_video():
    video_id = request.args.get("id")
    if not video_id:
        return jsonify({"message": "Podaj id filmu."}), 400

    video_doc = videos_collection.find_one({"_id": ObjectId(video_id)})
    if not video_doc or (video_doc.get("Status") != "PUBLISHED"):
        return jsonify({"message": "Film nie istnieje lub nie można go usunąć."}), 404

    idx = video_doc.get("FaissIndex")
    if idx is None:
        return jsonify({"message": "Nie można dokończyć usuwania filmu."}), 400

    video_faiss_index.remove_ids(np.array([idx], dtype=np.int64))
    videos_collection.delete_one({"_id": ObjectId(video_id)})
    persist_movie_index()

    return jsonify({"status": "deleted", "video_id": video_id}), 200


if __name__ == "__main__":
    app.run(host="localhost", port=5000, debug=True)
