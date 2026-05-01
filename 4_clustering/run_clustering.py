"""
Phase 1: Embedding-based clustering of informative app reviews
=============================================================
Run this on your local machine where HuggingFace is accessible.

Requirements:
    pip install sentence-transformers scikit-learn pandas numpy umap-learn matplotlib

Usage:
    python run_clustering.py --input coding_corpus.csv --k 11

Outputs (in ./clustering_output/):
    embeddings.npy              — sentence embedding matrix (n_reviews × 384)
    corpus.csv                  — filtered corpus with cluster labels
    cluster_report.txt          — readable cluster → codebook mapping
    umap_plot.png               — 2D scatter coloured by cluster
"""

import argparse, os, time, warnings
import pandas as pd
import numpy as np
warnings.filterwarnings('ignore')

# ── CLI ────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--input',  default='coding_corpus.csv', help='Path to corpus CSV')
parser.add_argument('--k',      type=int, default=11,     help='Number of clusters')
parser.add_argument('--k_min',  type=int, default=7,      help='Min k for silhouette sweep')
parser.add_argument('--k_max',  type=int, default=15,     help='Max k for silhouette sweep')
parser.add_argument('--outdir', default='clustering_output')
args = parser.parse_args()

os.makedirs(args.outdir, exist_ok=True)

# ── 1. LOAD & FILTER ───────────────────────────────────────────────────────────
print("Step 1: Loading data...")
df = pd.read_csv(args.input)
# Accept multiple input schemas:
# - scored_all-like files with pred_informative / p_informative
# - prefiltered coding_corpus.csv without those columns
if 'pred_informative' in df.columns:
    informative_mask = (df['pred_informative'] == 1.0)
elif 'p_informative' in df.columns:
    informative_mask = (pd.to_numeric(df['p_informative'], errors='coerce') >= 0.5)
else:
    # Already-filtered input (e.g., coding_corpus.csv)
    informative_mask = pd.Series(True, index=df.index)

corpus = df[
    informative_mask &
    (df['content'].notna()) &
    (df['content'].astype(str).str.strip() != '')
].copy().reset_index(drop=True)

if len(corpus) == 0:
    raise ValueError(
        "No reviews available after filtering. Check input file/schema and thresholds."
    )

def short_app(app_id):
    a = str(app_id)
    if 'speechblubs' in a: return 'SpeechBlubs'
    if 'abc_kids' in a or 'rvapp' in a: return 'ABCKids'
    if 'proloquo' in a: return 'Proloquo2Go'
    if 'autispark' in a: return 'AutiSpark'
    return a.split('.')[-1][:15]

corpus['app'] = corpus['app_id'].apply(short_app)
print(f"  Corpus: {len(corpus)} reviews")
print(f"  Apps:   {corpus['app'].value_counts().to_dict()}")

# ── 2. EMBED ───────────────────────────────────────────────────────────────────
embed_path = os.path.join(args.outdir, 'embeddings.npy')

if os.path.exists(embed_path):
    print(f"\nStep 2: Loading cached embeddings from {embed_path}")
    embeddings = np.load(embed_path)
else:
    print("\nStep 2: Generating sentence embeddings with all-MiniLM-L6-v2...")
    print("  This takes 5–10 min on CPU. Go make a coffee.")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    t0 = time.time()
    embeddings = model.encode(
        corpus['content'].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True   # L2 normalise → cosine similarity = dot product
    )
    print(f"  Done in {time.time()-t0:.1f}s. Shape: {embeddings.shape}")
    np.save(embed_path, embeddings)
    print(f"  Saved to {embed_path}")

# ── 3. CHOOSE k — silhouette sweep ────────────────────────────────────────────
print(f"\nStep 3: Silhouette sweep k={args.k_min}..{args.k_max}...")
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sweep = []
for k in range(args.k_min, args.k_max + 1):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(embeddings)
    sil = silhouette_score(embeddings, labels, sample_size=500, random_state=42)
    sweep.append({'k': k, 'inertia': km.inertia_, 'silhouette': sil})
    marker = " ← your codebook size" if k == 9 else ""
    print(f"  k={k:2d}  silhouette={sil:.4f}  inertia={km.inertia_:.1f}{marker}")

best_k = max(sweep, key=lambda x: x['silhouette'])['k']
print(f"\n  Best silhouette at k={best_k}  (using k={args.k} as specified)")

# ── 4. CLUSTER ─────────────────────────────────────────────────────────────────
print(f"\nStep 4: Clustering at k={args.k} (k-means + agglomerative)...")
from sklearn.cluster import AgglomerativeClustering

km_final = KMeans(n_clusters=args.k, random_state=42, n_init=20)
corpus['cluster_kmeans'] = km_final.fit_predict(embeddings)

# Agglomerative — only if n <= 5000
if len(corpus) <= 5000:
    agg = AgglomerativeClustering(n_clusters=args.k, linkage='ward')
    corpus['cluster_agg'] = agg.fit_predict(embeddings)
    print("  Both k-means and agglomerative complete.")
else:
    print("  Skipping agglomerative (n > 5000). Using k-means only.")
    corpus['cluster_agg'] = corpus['cluster_kmeans']

# ── 5. INSPECT — representative reviews per cluster ───────────────────────────
print(f"\nStep 5: Finding 5 reviews nearest centroid per cluster...")

def get_representative_reviews(X, labels, centroids, corpus_df, n_per_cluster=5):
    """Return top-n reviews nearest the centroid for each cluster."""
    results = {}
    for c in sorted(set(labels)):
        mask = labels == c
        idxs = np.where(mask)[0]
        dists = np.linalg.norm(X[idxs] - centroids[c], axis=1)
        top_idxs = idxs[np.argsort(dists)[:n_per_cluster]]
        results[c] = corpus_df.iloc[top_idxs][['content', 'score', 'app']].to_dict('records')
    return results

reps = get_representative_reviews(
    embeddings,
    corpus['cluster_kmeans'].values,
    km_final.cluster_centers_,
    corpus
)

# ── 6. WRITE REPORT ────────────────────────────────────────────────────────────
report_path = os.path.join(args.outdir, 'cluster_report.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("CLUSTER REPORT — sentence embedding k-means\n")
    f.write(f"k={args.k}  |  n_reviews={len(corpus)}\n")
    f.write("="*72 + "\n\n")
    f.write("YOUR CODEBOOK V2 THEMES FOR REFERENCE:\n")
    f.write("  T1  Model Pronunciation & Audio Quality\n")
    f.write("  T2  Visual Representation & Contextual Demonstration\n")
    f.write("  T3  Repetitive Practice & Feedback Loops\n")
    f.write("  T4  Vocabulary Breadth & Functional Language\n")
    f.write("  T5  AAC, Nonverbal & Multimodal Communication Support\n")
    f.write("  T7a Crashes / Loading   T7b Navigation/UI\n")
    f.write("  T7c Cross-Platform      T7d Data Persistence\n")
    f.write("  T8  Content Appropriateness   T9  Age Calibration\n\n")

    for c in sorted(reps.keys()):
        sub = corpus[corpus['cluster_kmeans'] == c]
        n = len(sub)
        neg = (sub['score'] <= 2).sum()
        pos = (sub['score'] >= 4).sum()
        app_mix = sub['app'].value_counts().to_dict()

        f.write(f"{'─'*72}\n")
        f.write(f"CLUSTER {c:02d}  n={n}  neg={neg}({100*neg//n}%)  pos={pos}({100*pos//n}%)\n")
        f.write(f"Apps: {app_mix}\n\n")
        f.write("Provisional label: [FILL IN AFTER READING]\n")
        f.write("Codebook match:    [T? or junk or new]\n")
        f.write("Notes:             []\n\n")
        f.write("Representative reviews (nearest centroid):\n")
        for i, rev in enumerate(reps[c]):
            text = str(rev['content'])[:300]
            f.write(f"  [{i+1}] ★{rev['score']:.0f} {rev['app']} | {text}\n")
        f.write("\n")

print(f"  Report saved to {report_path}")
corpus.to_csv(os.path.join(args.outdir, 'corpus_with_clusters.csv'), index=False)
print(f"  Corpus with cluster labels saved.")

# ── 7. UMAP VISUALISATION ──────────────────────────────────────────────────────
print("\nStep 6: UMAP 2D visualisation...")
try:
    import umap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    coords = reducer.fit_transform(embeddings)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    colors = cm.tab20(np.linspace(0, 1, args.k))

    # Left: coloured by cluster
    for c in range(args.k):
        mask = corpus['cluster_kmeans'] == c
        axes[0].scatter(coords[mask, 0], coords[mask, 1], c=[colors[c]], s=8,
                        alpha=0.6, label=f'C{c:02d}')
    axes[0].set_title(f'k-means k={args.k} — by cluster', fontsize=12)
    axes[0].legend(markerscale=2, fontsize=7, ncol=2, loc='upper right')
    axes[0].set_xlabel('UMAP 1'); axes[0].set_ylabel('UMAP 2')

    # Right: coloured by app
    app_colors = {'SpeechBlubs': '#378ADD', 'ABCKids': '#1D9E75',
                  'Proloquo2Go': '#534AB7', 'AutiSpark': '#D85A30'}
    for app, color in app_colors.items():
        mask = corpus['app'] == app
        if mask.sum() > 0:
            axes[1].scatter(coords[mask, 0], coords[mask, 1], c=color, s=8,
                            alpha=0.6, label=app)
    axes[1].set_title('UMAP — by app', fontsize=12)
    axes[1].legend(markerscale=2, fontsize=9)
    axes[1].set_xlabel('UMAP 1'); axes[1].set_ylabel('UMAP 2')

    plt.tight_layout()
    plot_path = os.path.join(args.outdir, 'umap_plot.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved to {plot_path}")
except ImportError:
    print("  umap-learn or matplotlib not installed — skipping plot.")
    print("  pip install umap-learn matplotlib")

print("\n✓ Done! Open clustering_output/cluster_report.txt and fill in the labels.")
print("  Your job now: read each cluster's reviews and write:")
print("    - Provisional label (what theme do these share?)")
print("    - Codebook match (T1-T9, junk, or new)")
print("    - Notes (what's interesting or surprising?)")


if __name__ == "__main__":
    pass  # All logic runs at module level via argparse above
