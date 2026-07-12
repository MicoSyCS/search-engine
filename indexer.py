import os
import re
import sys
import json
import math
import heapq
import zipfile
import warnings
from collections import defaultdict

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning, MarkupResemblesLocatorWarning
from nltk.stem import PorterStemmer

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

PARTIAL_DIR = "partial_indexes"
INDEX_PATH = "index.txt"
DOC_MAP_PATH = "doc_map.json"
LOOKUP_PATH = "offsets.json"   # term -> byte offset in index.txt
OFFLOAD_EVERY = 15_000  # offload to disk every N docs (ensures >=3 offloads on 55k corpus)

SIMHASH_BITS = 64  # fingerprint size in bits
SIMHASH_THRESHOLD = 3  # max ham dist for near duplicate

stemmer = PorterStemmer()

def tokenize(text):
    return re.findall(r'[a-zA-Z0-9]+', text.lower())


def parse_document(content):
    try:
        soup = BeautifulSoup(content, 'lxml')
    except Exception:
        soup = BeautifulSoup(content, 'html.parser')

    # collect importance boosts from title, headings, bold
    importance = defaultdict(int)
    title_tag = soup.find('title')
    if title_tag:
        for t in tokenize(title_tag.get_text()):
            importance[stemmer.stem(t)] += 3
    for tag in soup.find_all(['h1', 'h2', 'h3']):
        w = {'h1': 3, 'h2': 2, 'h3': 1}[tag.name]
        for t in tokenize(tag.get_text()):
            importance[stemmer.stem(t)] += w
    for tag in soup.find_all(['b', 'strong']):
        for t in tokenize(tag.get_text()):
            importance[stemmer.stem(t)] += 1

    tokens = [stemmer.stem(t) for t in tokenize(soup.get_text(separator=' '))]
    return tokens, dict(importance)


def simhash(tf_dict):
    vector = [0.0] * SIMHASH_BITS
    mask = (1 << SIMHASH_BITS) - 1

    for term, freq in tf_dict.items():
        h = hash(term) & mask
        for i in range(SIMHASH_BITS):
            if (h >> i) & 1:
                vector[i] += freq
            else:
                vector[i] -= freq

    fingerprint = 0
    for i in range(SIMHASH_BITS):
        if vector[i] > 0:
            fingerprint |= (1 << i)

    return fingerprint


def hamming_distance(a, b):
    return bin(a ^ b).count('1')


def is_near_duplicate(fingerprint, seen_fingerprints):
    for existing_fp in seen_fingerprints:
        if hamming_distance(fingerprint, existing_fp) <= SIMHASH_THRESHOLD:
            return True
    return False


#partial idx offload + merge
def offload(partial, num):
    os.makedirs(PARTIAL_DIR, exist_ok=True)
    path = os.path.join(PARTIAL_DIR, f"partial_{num:04d}.txt")
    with open(path, 'w', encoding='utf-8') as f:
        for term in sorted(partial):
            postings_str = ' '.join(
                f"{doc_id},{tf},{imp},{';'.join(str(p) for p in pos)}"
                for doc_id, tf, imp, pos in partial[term]
            )
            f.write(f"{term}\t{postings_str}\n")
    return path


def merge(partial_paths, output_path):
    handles = []
    heap = []
    lookup = {}  # term -> byte offset of its line in the final index

    for idx, path in enumerate(partial_paths):
        fh = open(path, 'r', encoding='utf-8')
        handles.append(fh)
        line = fh.readline()
        if line:
            term, rest = line.rstrip('\n').split('\t', 1)
            heapq.heappush(heap, (term, rest, idx))

    def advance(idx):
        line = handles[idx].readline()
        if line:
            term, rest = line.rstrip('\n').split('\t', 1)
            heapq.heappush(heap, (term, rest, idx))

    with open(output_path, 'w', encoding='utf-8') as out:
        cur_term = None
        cur_postings = []

        while heap:
            term, rest, idx = heapq.heappop(heap)

            if term != cur_term:
                if cur_term is not None:
                    cur_postings.sort()
                    lookup[cur_term] = out.tell()  # record where this line starts before writing
                    out.write(
                        cur_term + '\t' +
                        ' '.join(f"{d},{t},{i},{p}" for d, t, i, p in cur_postings) +
                        '\n'
                    )
                cur_term = term
                cur_postings = []

            for entry in rest.split(' '):
                d, t, i, p = entry.split(',', 3)
                cur_postings.append((int(d), int(t), int(i), p))

            advance(idx)

        if cur_term:
            cur_postings.sort()
            lookup[cur_term] = out.tell()  # last term
            out.write(
                cur_term + '\t' +
                ' '.join(f"{d},{t},{i},{p}" for d, t, i, p in cur_postings) +
                '\n'
            )

    for fh in handles:
        fh.close()

    return lookup


# main index build
def build_index(zip_path):
    doc_map = {}
    partial = defaultdict(list)
    partial_paths = []
    seen_fingerprints = set()
    doc_id = 0
    partial_num = 0
    docs_since_offload = 0
    duplicates_skipped = 0

    # store per doc data for norms
    doc_tf_weights = {}  # doc_id -> list of (1+log(tf))^2 values for L2 norm

    with zipfile.ZipFile(zip_path, 'r') as zf:
        entries = [n for n in zf.namelist() if not n.endswith('/')]

        for name in entries:
            try:
                with zf.open(name) as f:
                    data = json.load(f)
            except Exception:
                continue

            url = data.get('url', '').strip()
            content = data.get('content', '')
            if not url or not content:
                continue

            url = url.split('#')[0]  # strip fragment

            try:
                tokens, importance = parse_document(content)
            except Exception:
                continue

            if not tokens:
                continue

            #count term frequencies
            tf = defaultdict(int)
            positions = defaultdict(list)

            # track positions now
            for pos, tok in enumerate(tokens):
                tf[tok]+= 1
                positions[tok].append(pos)

            # detect near duplicates w simhash here
            fp = simhash(tf)
            if is_near_duplicate(fp, seen_fingerprints):
                duplicates_skipped += 1
                continue  # skip doc
            seen_fingerprints.add(fp)

        #2/3 gram indexing
            for i in range(len(tokens) - 1):
                bigram = tokens[i] + '_' + tokens[i + 1]
                tf[bigram] += 1
                positions[bigram].append(i)
            for i in range(len(tokens)-2):
                trigram = tokens[i] + '_' + tokens[i + 1] + '_' + tokens[i + 2]
                tf[trigram] += 1
                positions[trigram].append(i)

            # compute L2 norm of document vector
            # only use unigram terms for norm
            sum_sq = 0.0
            for term, freq in tf.items():
                if '_' not in term:  # unigrams only for norm
                    w = 1.0 + math.log(freq) if freq > 0 else 0.0
                    sum_sq += w * w
            doc_norm = math.sqrt(sum_sq) if sum_sq > 0 else 1.0

            doc_map[doc_id] = {"url": url, "len": len(tokens), "norm": round(doc_norm, 4)}

            for term, freq in tf.items():
                partial[term].append((doc_id, freq, importance.get(term, 0), positions[term]))

            doc_id += 1
            if doc_id % 100 == 0:
                print(f"processed {doc_id:,} docs")
            docs_since_offload += 1

            if docs_since_offload >= OFFLOAD_EVERY:
                path = offload(partial, partial_num)
                partial_paths.append(path)
                partial = defaultdict(list)
                partial_num += 1
                docs_since_offload = 0
                print(f"offloaded partial index #{partial_num} ({doc_id:,} docs processed, "
                      f"{duplicates_skipped:,} duplicates skipped so far)")

    #final offload of remaining data
    if partial:
        path = offload(partial, partial_num)
        partial_paths.append(path)
        partial_num += 1
        print(f"offloaded partial index #{partial_num} ({doc_id:,} docs total, "
              f"{duplicates_skipped:,} duplicates skipped)")

    # create doc_map.json
    with open(DOC_MAP_PATH, 'w', encoding='utf-8') as f:
        json.dump(doc_map, f)

    print(f"Merging {len(partial_paths)} partial indexes")
    lookup = merge(partial_paths, INDEX_PATH)

    # write  term -> offset lookup
    with open(LOOKUP_PATH, 'w', encoding='utf-8') as f:
        json.dump(lookup, f)

    return doc_id, len(partial_paths), duplicates_skipped


# ENTRY
if __name__ == '__main__':
    zip_path = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'developer.zip')

    total_docs, num_partials, dupes = build_index(zip_path)

    unique_tokens = sum(1 for _ in open(INDEX_PATH, encoding='utf-8'))
    size_kb = os.path.getsize(INDEX_PATH) / 1024

    print(f"\nDocuments indexed   : {total_docs:,}")
    print(f"Duplicates skipped  : {dupes:,}")
    print(f"Unique tokens       : {unique_tokens:,}")
    print(f"Index size on disk  : {size_kb:,.1f} KB")
    print(f"Partial indexes     : {num_partials}")