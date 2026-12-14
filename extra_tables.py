"""Typeset the transition, outcome and routing tables used by the paper."""
from figures import OUT, DATA, rows, table


def fmt(value, signed=False):
    return (f"$%+.4f$" % float(value)) if signed else f"{float(value):.4f}"


def write_transitions():
    names = ["Hit / hit", "Hit / empty", "Empty / hit", "Empty / empty"]
    selected = [r for r in rows("breakdown") if r["partition"] == "word_list"
                and r["dataset"] == "nfcorpus"]
    labels = {"nonempty_to_nonempty": names[0], "nonempty_to_empty": names[1],
              "empty_to_nonempty": names[2], "empty_to_empty": names[3]}
    lines = []
    for r in selected:
        parts = [labels[r["group"]], f"{int(r['trials']):,}", r["distinct_qids"]]
        parts += [fmt(r[k]) for k in ("word_clean_ndcg10", "word_ndcg10",
                                       "rrf_ndcg10", "repair_ndcg10")]
        parts += [fmt(r[k], True) for k in ("repair_minus_rrf", "contribution_all_attempts")]
        lines.append(" & ".join(parts) + r" \\")
    table("transitions", lines)


def write_outcomes():
    names = {"indexed": "Indexed", "restored": "Restored", "uncorrected": "No candidate",
             "miscorrected": "Wrong choice", "no_edit": "No edit"}
    lines = []
    for d in DATA:
        if lines:
            lines.append(r"\midrule")
        for r in rows("breakdown"):
            if r["dataset"] != d or r["partition"] != "edited_token" or int(r["trials"]) == 0:
                continue
            parts = [names[r["group"]], f"{int(r['trials']):,}", fmt(r["rrf_ndcg10"]),
                     fmt(r["repair_ndcg10"]), fmt(r["repair_minus_rrf"], True)]
            lines.append(" & ".join(parts) + r" \\")
    table("outcomes", lines)


def write_policies():
    values = {(r["dataset"], r["condition"], r["method"]): r for r in rows("extension")}
    labels = {"k0": "RRF (0)", "k10": "RRF (10)", "k60": "RRF (60)",
              "k100": "RRF (100)", "repair": "Repair", "any": "Any", "unique": "Unique"}
    lines = []
    for d in DATA:
        if lines:
            lines.append(r"\midrule")
        for m, label in labels.items():
            r = values[d, "pooled", m]
            parts = [DATA[d] if m == "k0" else "", label]
            for condition in ("clean", "delete", "swap", "pooled"):
                v = values[d, condition, m]
                parts.append(fmt(v["ndcg10"]) + " / " + fmt(v["recall100"]))
            parts += [f"{100 * float(r['repair_share']):.1f}" + r"\%",
                      "$[%+.4f,%+.4f]$" % (float(r["lo"]), float(r["hi"])) if m != "k60" else "baseline"]
            lines.append(" & ".join(parts) + r" \\")
    table("policies", lines)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    write_transitions()
    write_outcomes()
    write_policies()
