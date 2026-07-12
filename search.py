"""
python search.py [index_path] [doc_map_path]
"""

import os
import sys
import json
import math
import time
import re
from nltk.stem import PorterStemmer

INDEX_PATH = "index.txt"
DOC_MAP_PATH = "doc_map.json"
LOOKUP_PATH = "offsets.json"
TOP_K = 5

# a doc must contain at least this fraction of the query terms to count as a match
COORD_THRESHOLD = 0.75

# only run proximity scoring on this many top candidates (by cosine score)
#i made this change so we only compute proxim for the best candidates, should be faster that wau
PROX_CANDIDATES = 30

stemmer = PorterStemmer()

# load the term -> offset map the indexer wrote, so we dont have to scan the whole
# index at startup just to find where each term lives
def load_offset_index(lookup_path):
    with open(lookup_path, 'r', encoding='utf-8') as f:
        return json.load(f)

# read postings from disk at query time
def fetch_postings(term, offsets, index_path):
    if term not in offsets:
        return []
    with open(index_path, 'r', encoding='utf-8') as f:
        f.seek(offsets[term])
        line = f.readline().rstrip('\n')
    _, raw = line.split('\t', 1)
    postings = []
    for entry in raw.split(' '):
        parts = entry.split(',', 3)  # doc_id, tf, imp, positions
        doc_id = int(parts[0])
        tf = int(parts[1])
        imp = int(parts[2])
        postings.append((doc_id, tf, imp))
    return postings # list of doc_id, tf, importance for term

# same as fetch_postings but also reads the positions for proximity scoring
def fetch_postings_with_positions(term, offsets, index_path):
    if term not in offsets:
        return []
    with open(index_path, 'r', encoding='utf-8') as f:
        f.seek(offsets[term])
        line = f.readline().rstrip('\n')
    _, raw = line.split('\t', 1)
    postings = []
    for entry in raw.split(' '):
        parts = entry.split(',', 3)  # doc_id, tf, imp, positions
        doc_id = int(parts[0])
        tf = int(parts[1])
        imp = int(parts[2])
        positions = [int(p) for p in parts[3].split(';') if p] if len(parts) > 3 and parts[3] else []
        postings.append((doc_id, tf, imp, positions))
    return postings

def tokenize_query(query):
    return [stemmer.stem(t) for t in re.findall(r'[a-zA-Z0-9]+', query.lower())]


# proximity scoring from lecture 23 - find smallest window containing the query
# terms in a doc, smaller window = higher score
def compute_proximity_score(term_positions_in_doc, num_query_terms):
    if len(term_positions_in_doc) < 2:
        return 0.0

    # merge all positions with their term labels, sorted by position
    all_pos = []
    for term, positions in term_positions_in_doc.items():
        for p in positions:
            all_pos.append((p, term))
    all_pos.sort()

    if len(all_pos) < 2:
        return 0.0

    #the sliding window
    best_window = float('inf')
    best_term_count = 0
    term_count_in_window = {}
    left = 0

    for right in range(len(all_pos)):
        r_term = all_pos[right][1]
        term_count_in_window[r_term] = term_count_in_window.get(r_term, 0) + 1

        # shrink window from left while we still have all curr distinct terms
        while left < right:
            l_term = all_pos[left][1]
            if term_count_in_window[l_term] > 1:
                term_count_in_window[l_term] -= 1
                left += 1
            else:
                break

        distinct = len(term_count_in_window)
        window_size = all_pos[right][0] - all_pos[left][0] + 1

        if distinct > best_term_count or (distinct == best_term_count and window_size < best_window):
            best_term_count = distinct
            best_window = window_size

    if best_window == float('inf') or best_window <= 0:
        return 0.0

    coverage = best_term_count / num_query_terms
    return coverage * (1.0 / math.log(1 + best_window))


# rank with cosine similarity here
def search(query, offsets, index_path, doc_map, total_docs, doc_norms, top_k=TOP_K):

    terms = tokenize_query(query)
    if not terms:
        return []

    # count query term frequencies
    query_tf = {}
    for t in terms:
        query_tf[t] = query_tf.get(t, 0) + 1

    unique_terms = list(query_tf.keys())

    term_postings = {}
    for t in unique_terms:
        raw = fetch_postings_with_positions(t, offsets, index_path)
        if raw:
            term_postings[t] = {doc_id: (tf, imp, positions) for doc_id, tf, imp, positions in raw}

    if not term_postings:
        return []

    # query weights ltc: 1 + log(tf) * idf
    query_weights = {}
    for t in unique_terms:
        if t not in term_postings:
            continue
        qtf = query_tf[t]
        tf_wt = 1.0 + math.log(qtf) if qtf > 0 else 0.0
        df = len(term_postings[t])
        idf = math.log(total_docs / df) if df > 0 else 0.0
        query_weights[t] = tf_wt * idf

    # cosine normalize the query vector
    q_norm = math.sqrt(sum(w * w for w in query_weights.values()))
    if q_norm > 0:
        for t in query_weights:
            query_weights[t] /= q_norm

    doc_match_counts = {}
    for t in term_postings:
        for doc_id in term_postings[t]:
            doc_match_counts[doc_id] = doc_match_counts.get(doc_id, 0) + 1

    min_required = math.ceil(len(unique_terms) * COORD_THRESHOLD)
    common_docs = {d for d, c in doc_match_counts.items() if c >= min_required}
    if not common_docs:
        return []

    # cosine similarity score
    scores = {}
    for doc_id in common_docs:
        score = 0.0
        norm = doc_norms.get(doc_id, 1.0)

        for t in unique_terms:
            if t not in term_postings or doc_id not in term_postings[t]:
                continue
            tf, imp, _ = term_postings[t][doc_id]

            # document weight ln
            w_d = (1.0 + math.log(tf)) / norm if norm > 0 else 0.0
            w_q = query_weights.get(t, 0.0)
            score += w_q * w_d

            # importance boost for words in title or headings orbold
            if imp > 0:
                score += imp * 0.3 / norm if norm > 0 else 0.0

        scores[doc_id] = score

    # proxim bonus
    if len(unique_terms) >= 2:
        top_candidates = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:PROX_CANDIDATES]
        for doc_id, _ in top_candidates:
            positions_in_doc = {}
            for t in unique_terms:
                if t in term_postings and doc_id in term_postings[t]:
                    positions_in_doc[t] = term_postings[t][doc_id][2]

            if len(positions_in_doc) >= 2:
                prox_score = compute_proximity_score(positions_in_doc, len(unique_terms))
                scores[doc_id] = scores.get(doc_id, 0.0) + prox_score * 0.5

    # I added the bigram and trigram bonuses here lmkif it works
    if len(terms) >= 2:
        for i in range(len(terms) - 1):
            bigram = terms[i] + '_' + terms[i + 1]
            bigram_postings = fetch_postings(bigram, offsets, index_path)
            if bigram_postings:
                bigram_docs = {d: (tf, imp) for d, tf, imp in bigram_postings}
                df_bi = len(bigram_docs)
                idf_bi = math.log(total_docs / df_bi) if df_bi > 0 else 0.0
                for doc_id in common_docs:
                    if doc_id in bigram_docs:
                        tf_bi, _ = bigram_docs[doc_id]
                        norm = doc_norms.get(doc_id, 1.0)
                        w_d = (1.0 + math.log(tf_bi)) / norm if norm > 0 else 0.0
                        scores[doc_id] = scores.get(doc_id, 0.0) + w_d * idf_bi * 0.5

    if len(terms) >= 3:
        for i in range(len(terms) - 2):
            trigram = terms[i] + '_' + terms[i + 1] + '_' + terms[i + 2]
            trigram_postings = fetch_postings(trigram, offsets, index_path)
            if trigram_postings:
                trigram_docs = {d: (tf, imp) for d, tf, imp in trigram_postings}
                df_tri = len(trigram_docs)
                idf_tri = math.log(total_docs / df_tri) if df_tri > 0 else 0.0
                for doc_id in common_docs:
                    if doc_id in trigram_docs:
                        tf_tri, _ = trigram_docs[doc_id]
                        norm = doc_norms.get(doc_id, 1.0)
                        w_d = (1.0 + math.log(tf_tri)) / norm if norm > 0 else 0.0
                        scores[doc_id] = scores.get(doc_id, 0.0) + w_d * idf_tri * 1.0

    # sort by score descending, return top_k
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results = []
    for doc_id, score in ranked:
        entry = doc_map.get(str(doc_id), {})
        if isinstance(entry, dict):
            url = entry.get("url", f"[unknown doc {doc_id}]")
        else:
            url = entry
        results.append((url, score))
    return results







def main():
    index_path = sys.argv[1] if len(sys.argv) > 1 else INDEX_PATH
    doc_map_path = sys.argv[2] if len(sys.argv) > 2 else DOC_MAP_PATH

    if not os.path.exists(index_path):
        print(f"'{index_path}' not found, run the indexer first")
        sys.exit(1)
    if not os.path.exists(doc_map_path):
        print(f"'{doc_map_path}' not found, run indexer.py first.")
        sys.exit(1)
    if not os.path.exists(LOOKUP_PATH):
        print(f"'{LOOKUP_PATH}' not found, run indexer.py first.")
        sys.exit(1)

    print("opening doc_map")
    with open(doc_map_path, 'r', encoding='utf-8') as f:
        doc_map = json.load(f)
    total_docs = len(doc_map)
    print(f"{total_docs:,} documents in corpus")

    #pull out doc norms for cosine norm
    doc_norms = {}
    for did, entry in doc_map.items():
        if isinstance(entry, dict):
            doc_norms[int(did)] = entry.get("norm", 1.0)
        else:
            doc_norms[int(did)] = 1.0
    print(f"loaded {len(doc_norms):,} document norms")

    t0 = time.time()
    offsets = load_offset_index(LOOKUP_PATH)
    print(f"{len(offsets):,} terms loaded in {time.time() - t0:.2f}s")

    print("ready - enter query, ctrl + c to exit")

    while True:
        try:
            query = input("\n>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nexiting")
            break

        if not query:
            continue

        t_start = time.time()
        results = search(query, offsets, index_path, doc_map, total_docs, doc_norms)
        elapsed_ms = (time.time() - t_start) * 1000

        if not results:
            print(f"no results ({elapsed_ms:.1f} ms)")
        else:
            print(f"returned {len(results)} results in {elapsed_ms:.1f} ms:\n")
            for rank, (url, score) in enumerate(results, 1):
                print(f"{rank}. {url}")


if __name__ == '__main__':
    main()