import math
import random
import networkx as nx
import numpy as np

BENFORD_EXPECTED = np.array([math.log10(1.0 + 1.0 / d) for d in range(1, 10)], dtype=np.float64)

def generate_transaction_dataset(
    num_accounts: int = 36,
    num_normal_txs: int = 160,
    seed: int = 42,
) -> dict:
    """Generates a realistic fintech transaction network with planted fraud rings and structuring."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    accounts = []
    for i in range(num_accounts):
        acc_id = f"ACC-{1000 + i}"
        role = "retail_user"
        if i in (0, 1, 2, 3):
            role = "suspected_ring"
        elif i in (4, 5):
            role = "suspected_mule"
        elif i in (6, 7):
            role = "merchant_hub"
        accounts.append({"id": acc_id, "label": acc_id, "archetype": role})

    transactions = []
    tx_counter = 1

    # 1. Organic Benford-distributed peer-to-peer & merchant transactions
    for _ in range(num_normal_txs):
        src = rng.randrange(6, num_accounts)
        dst = rng.randrange(6, num_accounts)
        if src == dst:
            dst = (dst + 1) % num_accounts
        # Log-uniform distribution naturally obeys Benford's Law
        amount = round(float(10 ** np_rng.uniform(1.3, 3.8)), 2)
        transactions.append({
            "tx_id": f"TX-{tx_counter:04d}",
            "source": accounts[src]["id"],
            "target": accounts[dst]["id"],
            "amount": amount,
            "minute_offset": rng.randint(0, 1440),
        })
        tx_counter += 1

    # 2. Planted Circular Money-Laundering Ring (ACC-1000 -> 1001 -> 1002 -> 1003 -> 1000)
    ring_nodes = [accounts[0]["id"], accounts[1]["id"], accounts[2]["id"], accounts[3]["id"]]
    base_ring_amt = 9450.00
    for cycle in range(3):
        t0 = 300 + cycle * 180
        for idx in range(len(ring_nodes)):
            u = ring_nodes[idx]
            v = ring_nodes[(idx + 1) % len(ring_nodes)]
            # Slight layering skim (1.5% fee per hop)
            amt = round(base_ring_amt * ((0.985) ** idx), 2)
            transactions.append({
                "tx_id": f"TX-{tx_counter:04d}",
                "source": u,
                "target": v,
                "amount": amt,
                "minute_offset": t0 + idx * 7,
            })
            tx_counter += 1

    # 3. Planted Structuring / Smurfing Mule Hub (ACC-1004 & ACC-1005 receiving repeated $9,800-$9,950 bursts)
    for mule_idx in (4, 5):
        mule_id = accounts[mule_idx]["id"]
        for burst in range(9):
            sender_idx = rng.randrange(8, num_accounts)
            amt = round(rng.uniform(9750.0, 9980.0), 2)  # Just under $10,000 AML threshold
            transactions.append({
                "tx_id": f"TX-{tx_counter:04d}",
                "source": accounts[sender_idx]["id"],
                "target": mule_id,
                "amount": amt,
                "minute_offset": 600 + burst * 4,
            })
            tx_counter += 1
        # Rapid cash-out hop to external off-ramp
        transactions.append({
            "tx_id": f"TX-{tx_counter:04d}",
            "source": mule_id,
            "target": accounts[6]["id"],
            "amount": 85000.00,
            "minute_offset": 645,
        })
        tx_counter += 1

    return {"accounts": accounts, "transactions": transactions}
def compute_benford_analysis(amounts: list[float]) -> dict:
    """Computes observed vs. expected Benford's Law first-digit frequencies and Chi-Square stat."""
    leading_digits = []
    for amt in amounts:
        s = f"{abs(amt):.6f}".lstrip("0").lstrip(".")
        if s and s[0].isdigit() and s[0] != "0":
            leading_digits.append(int(s[0]))

    total = max(len(leading_digits), 1)
    observed_counts = np.array([leading_digits.count(d) for d in range(1, 10)], dtype=np.float64)
    observed_freq = observed_counts / total
    expected_counts = BENFORD_EXPECTED * total

    chi_square = float(np.sum(((observed_counts - expected_counts) ** 2) / np.maximum(expected_counts, 1e-6)))

    digits_breakdown = [
        {
            "digit": d,
            "observed_pct": round(float(observed_freq[d - 1]) * 100.0, 1),
            "expected_pct": round(float(BENFORD_EXPECTED[d - 1]) * 100.0, 1),
        }
        for d in range(1, 10)
    ]

    return {
        "chi_square": round(chi_square, 2),
        "critical_value_05": 15.51,  # df = 8, alpha = 0.05
        "anomalous_distribution": chi_square > 15.51,
        "digits": digits_breakdown,
    }

def analyze_fraud_network(accounts: list[dict], transactions: list[dict]) -> dict:
    """Runs Graph Theory (Tarjan SCC, PageRank, Degree) + Statistical Anomaly Detection."""
    g = nx.DiGraph()
    for acc in accounts:
        g.add_node(acc["id"], label=acc.get("label", acc["id"]))

    edge_agg: dict[tuple[str, str], dict] = {}
    in_volumes: dict[str, float] = {acc["id"]: 0.0 for acc in accounts}
    out_volumes: dict[str, float] = {acc["id"]: 0.0 for acc in accounts}
    tx_counts: dict[str, int] = {acc["id"]: 0 for acc in accounts}
    all_amounts: list[float] = []

    for tx in transactions:
        u, v, amt = tx["source"], tx["target"], float(tx["amount"])
        if u not in g:
            g.add_node(u, label=u)
            in_volumes[u] = out_volumes[u] = 0.0
            tx_counts[u] = 0
        if v not in g:
            g.add_node(v, label=v)
            in_volumes[v] = out_volumes[v] = 0.0
            tx_counts[v] = 0

        all_amounts.append(amt)
        out_volumes[u] += amt
        in_volumes[v] += amt
        tx_counts[u] += 1
        tx_counts[v] += 1

        if (u, v) not in edge_agg:
            edge_agg[(u, v)] = {"source": u, "target": v, "total_amount": 0.0, "count": 0}
        edge_agg[(u, v)]["total_amount"] = round(edge_agg[(u, v)]["total_amount"] + amt, 2)
        edge_agg[(u, v)]["count"] += 1

    for (u, v), stats in edge_agg.items():
        g.add_edge(u, v, weight=stats["total_amount"], count=stats["count"])

    # 1. Tarjan's Strongly Connected Components (detect closed laundering cycles of size >= 3)
    sccs = [sorted(list(comp)) for comp in nx.strongly_connected_components(g) if len(comp) >= 3]
    ring_members = {node_id for comp in sccs for node_id in comp}

    # 2. Weighted PageRank Centrality
    pagerank = nx.pagerank(g, weight="weight") if len(g) > 0 else {}
    pr_values = np.array(list(pagerank.values())) if pagerank else np.array([0.0])
    pr_mean, pr_std = float(np.mean(pr_values)), max(float(np.std(pr_values)), 1e-6)

    # 3. Transaction Velocity Z-Scores
    counts_arr = np.array([tx_counts[n] for n in g.nodes()], dtype=np.float64)
    cnt_mean, cnt_std = float(np.mean(counts_arr)), max(float(np.std(counts_arr)), 1e-6)

    # 4. Benford's Law Global & Per-Node Structuring Check
    benford_summary = compute_benford_analysis(all_amounts)

    # Deterministic circular layout coordinates for clean frontend SVG graph rendering
    pos = nx.spring_layout(g, k=1.4, iterations=60, seed=42)

    scored_nodes = []
    for node_id in g.nodes():
        in_vol = in_volumes[node_id]
        out_vol = out_volumes[node_id]
        total_vol = in_vol + out_vol
        velocity_z = (tx_counts[node_id] - cnt_mean) / cnt_std
        pr_z = (pagerank.get(node_id, 0.0) - pr_mean) / pr_std

        # Pass-through ratio: mules receive large inbound funds and rapidly forward >75%
        passthrough_ratio = (min(in_vol, out_vol) / max(in_vol, out_vol)) if max(in_vol, out_vol) > 0 else 0.0

        reasons = []
        score = 8.0  # Baseline noise floor

        if node_id in ring_members:
            score += 48.0
            reasons.append("Member of closed circular SCC laundering cycle")

        if velocity_z > 1.8:
            score += min(28.0, velocity_z * 9.0)
            reasons.append(f"High transaction velocity burst (Z = {velocity_z:.2f})")

        if pr_z > 1.5:
            score += min(22.0, pr_z * 8.0)
            reasons.append(f"Elevated weighted PageRank centrality (Z = {pr_z:.2f})")

        if passthrough_ratio > 0.75 and total_vol > 25000:
            score += 18.0
            reasons.append(f"Rapid pass-through mule flow ({passthrough_ratio * 100:.0f}% symmetry)")

        risk_score = min(99, max(1, round(score)))
        risk_tier = "CRITICAL" if risk_score >= 75 else "ELEVATED" if risk_score >= 45 else "NORMAL"

        x_norm = round((float(pos[node_id][0]) + 1.0) * 50.0, 2)
        y_norm = round((float(pos[node_id][1]) + 1.0) * 50.0, 2)

        scored_nodes.append({
            "id": node_id,
            "risk_score": risk_score,
            "risk_tier": risk_tier,
            "in_volume": round(in_vol, 2),
            "out_volume": round(out_vol, 2),
            "tx_count": tx_counts[node_id],
            "pagerank": round(pagerank.get(node_id, 0.0), 4),
            "velocity_z": round(velocity_z, 2),
            "in_laundering_ring": node_id in ring_members,
            "reasons": reasons if reasons else ["Normal organic transaction behavior"],
            "x": x_norm,
            "y": y_norm,
        })

    scored_nodes.sort(key=lambda x: x["risk_score"], reverse=True)
    flagged_edges = []
    for edge in edge_agg.values():
        is_ring_edge = edge["source"] in ring_members and edge["target"] in ring_members
        is_structuring = edge["count"] >= 3 and (edge["total_amount"] / edge["count"]) >= 9000
        flagged_edges.append({
            **edge,
            "suspicious": is_ring_edge or is_structuring,
        })

    return {
        "summary": {
            "total_accounts": len(scored_nodes),
            "total_transactions": len(transactions),
            "total_volume": round(sum(all_amounts), 2),
            "critical_accounts": sum(1 for n in scored_nodes if n["risk_tier"] == "CRITICAL"),
            "detected_rings": sccs,
        },
        "benford": benford_summary,
        "nodes": scored_nodes,
        "edges": flagged_edges,
    }
