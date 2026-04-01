import argparse
import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from getpass import getpass
from pathlib import Path
from textwrap import dedent

BASE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = BASE_DIR / ".vendor"
if VENDOR_DIR.exists():
    sys.path.insert(0, str(VENDOR_DIR))

GROQ_IMPORT_ERROR = None
try:
    from groq import Groq
except Exception as exc:
    Groq = None
    GROQ_IMPORT_ERROR = exc

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")


MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 1000
REPORTS_DIR = BASE_DIR / "futureflex_reports"
CONFIG_PATH = BASE_DIR / "futureflex_config.json"
API_KEY_PATH = BASE_DIR / "groq_api_key.txt"
HISTORY_PATH = REPORTS_DIR / "forecast_history.jsonl"
CSV_PATH = REPORTS_DIR / "forecast_metrics.csv"
USER_AGENT = "FutureFlexAI/1.0 (+signal forecasting bot)"
NEWS_WINDOW_HOURS = 48

PRESET_TOPICS = {
    "ai": "AI Healthcare",
    "crypto": "Crypto Markets",
    "climate": "Climate Tech",
    "markets": "Global Markets",
    "nvidia": "Nvidia stock sentiment",
    "remote": "The future of remote work",
    "geopolitics": "Global geopolitics and power shifts",
    "politics": "Political power shifts and elections",
    "education": "The future of education systems",
    "science": "Scientific breakthroughs and research direction",
    "energy": "Global energy transition and security",
    "defense": "Defense strategy and military balance",
    "health": "Global public health systems",
    "society": "Social change, labor, and institutions",
}

POSITIVE_WORDS = {
    "growth", "surge", "beat", "bullish", "breakthrough", "record", "win", "strong",
    "upside", "adoption", "approval", "expand", "partnership", "launch", "gain",
}

NEGATIVE_WORDS = {
    "fall", "drop", "bearish", "risk", "fraud", "slowdown", "lawsuit", "ban",
    "concern", "warning", "selloff", "layoff", "crash", "loss", "decline", "weak",
}

HYPE_WORDS = {
    "viral", "hype", "moon", "mania", "buzz", "explosive", "massive", "trend",
}

REGULATION_WORDS = {
    "regulation", "lawsuit", "ban", "compliance", "policy", "probe", "court", "antitrust",
}

R = "\033[91m"
Y = "\033[93m"
G = "\033[92m"
B = "\033[94m"
C = "\033[96m"
W = "\033[97m"
DM = "\033[2m"
BD = "\033[1m"
RS = "\033[0m"


def line(color=C, char="=", width=72):
    print(f"{color}{char * width}{RS}")


def header():
    line(B)
    print(f"{B}{BD}  FUTUREFLEX AI - CONTINUOUS FORECAST ENGINE{RS}")
    print(f"{W}  Pull signals, synthesize them, and save rolling future forecasts{RS}")
    print(f"{DM}  Provider: Groq | Sources: Google News RSS, Reddit search, Hacker News search{RS}")
    line(B)
    print()


def ensure_reports_dir():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_config():
    if not CONFIG_PATH.exists():
        return {}
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_config(config):
    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")


def load_history():
    if not HISTORY_PATH.exists():
        return []
    rows = []
    for line_text in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
        line_text = line_text.strip()
        if not line_text:
            continue
        try:
            rows.append(json.loads(line_text))
        except Exception:
            continue
    return rows


def append_history(row):
    ensure_reports_dir()
    with HISTORY_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_metrics_csv(topic, features, ml_result):
    ensure_reports_dir()
    fieldnames = [
        "timestamp",
        "topic",
        "source_count",
        "news_count",
        "social_count",
        "contradiction_count",
        "sentiment_balance",
        "signal_strength",
        "forecast_score",
        "base_direction",
        "ensemble_score",
        "ensemble_direction",
        "confidence",
    ]
    row = {
        "timestamp": iso_now(),
        "topic": topic,
        "source_count": features["source_count"],
        "news_count": features["news_count"],
        "social_count": features["social_count"],
        "contradiction_count": features["contradiction_count"],
        "sentiment_balance": features["sentiment_balance"],
        "signal_strength": features["signal_strength"],
        "forecast_score": features["forecast_score"],
        "base_direction": features["direction"],
        "ensemble_score": ml_result["ensemble_score"],
        "ensemble_direction": ml_result["direction"],
        "confidence": ml_result["confidence"],
    }
    write_header = not CSV_PATH.exists()
    with CSV_PATH.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def iso_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def utc_now():
    return datetime.now(timezone.utc)


def format_local_time(dt):
    return dt.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def short_path(path):
    try:
        return str(Path(path).resolve())
    except Exception:
        return str(path)


def fetch_text(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        raise RuntimeError(f"Network fetch failed for {url}: {exc}") from exc


def parse_datetime(value):
    try:
        return parsedate_to_datetime(value).astimezone(timezone.utc)
    except Exception:
        return None


def within_window(dt, hours=NEWS_WINDOW_HOURS):
    if dt is None:
        return False
    return utc_now() - dt <= timedelta(hours=hours)


def normalize_entry(source, title, url, published_at=None, summary=""):
    return {
        "source": source,
        "title": " ".join(title.split()) if title else "",
        "url": url.strip() if url else "",
        "published_at": published_at.isoformat() if published_at else "",
        "summary": " ".join(summary.split()) if summary else "",
    }


def tokenize(text):
    letters = []
    for char in text.lower():
        letters.append(char if char.isalnum() else " ")
    return [part for part in "".join(letters).split() if part]


def mean(values):
    return sum(values) / len(values) if values else 0.0


def safe_div(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def clip(value, lower, upper):
    return max(lower, min(upper, value))


def score_text(text):
    words = tokenize(text)
    positive = sum(1 for word in words if word in POSITIVE_WORDS)
    negative = sum(1 for word in words if word in NEGATIVE_WORDS)
    hype = sum(1 for word in words if word in HYPE_WORDS)
    regulation = sum(1 for word in words if word in REGULATION_WORDS)
    return {
        "positive": positive,
        "negative": negative,
        "hype": hype,
        "regulation": regulation,
        "word_count": len(words),
    }


def fetch_google_news(topic, query_suffix="", limit=8):
    query = f"{topic} {query_suffix}".strip()
    url = "https://news.google.com/rss/search?q=" + urllib.parse.quote(query)
    xml_text = fetch_text(url)
    root = ET.fromstring(xml_text)
    items = []
    for item in root.findall("./channel/item"):
        title = item.findtext("title", default="")
        link = item.findtext("link", default="")
        pub_date = parse_datetime(item.findtext("pubDate", default=""))
        if pub_date and not within_window(pub_date):
            continue
        items.append(
            normalize_entry(
                source="Google News",
                title=title,
                url=link,
                published_at=pub_date,
                summary=item.findtext("description", default=""),
            )
        )
        if len(items) >= limit:
            break
    return items


def safe_fetch(fetch_fn, source_name, *args, **kwargs):
    try:
        return fetch_fn(*args, **kwargs)
    except Exception as exc:
        print(f"{Y}Source warning:{RS} {source_name} skipped. {exc}")
        return []


def topic_queries(topic):
    lower_topic = topic.lower()
    if "geopolitic" in lower_topic or "defense" in lower_topic or "military" in lower_topic:
        return {
            "hard_news": "Reuters OR AP OR Foreign Affairs OR CSIS OR Brookings OR Chatham House",
            "analysis": "analysis OR sanctions OR alliance OR conflict OR summit",
            "contradictions": "contrarian OR de-escalation OR stalemate OR intelligence failure OR warning",
        }
    if "politic" in lower_topic or "election" in lower_topic or "government" in lower_topic:
        return {
            "hard_news": "Reuters OR AP OR Politico OR BBC OR major election coverage",
            "analysis": "analysis OR poll shift OR coalition OR protest OR legislation",
            "contradictions": "contrarian OR backlash OR low turnout OR court challenge OR warning",
        }
    if "education" in lower_topic or "school" in lower_topic or "university" in lower_topic:
        return {
            "hard_news": "UNESCO OR OECD OR Reuters OR education research",
            "analysis": "analysis OR policy change OR enrollment OR funding OR AI in education",
            "contradictions": "contrarian OR dropout OR teacher shortage OR warning OR equity gap",
        }
    if "science" in lower_topic or "research" in lower_topic or "biotech" in lower_topic:
        return {
            "hard_news": "Nature OR Science OR Reuters OR research journal",
            "analysis": "analysis OR breakthrough OR replication OR funding OR regulation",
            "contradictions": "contrarian OR failed trial OR replication crisis OR warning OR slowdown",
        }
    if "health" in lower_topic or "healthcare" in lower_topic or "public health" in lower_topic:
        return {
            "hard_news": "WHO OR Reuters OR Lancet OR medical journal",
            "analysis": "analysis OR outbreak OR approval OR staffing OR policy",
            "contradictions": "contrarian OR side effects OR shortage OR warning OR access gap",
        }
    if "energy" in lower_topic or "oil" in lower_topic or "power" in lower_topic:
        return {
            "hard_news": "Reuters OR IEA OR Bloomberg OR Financial Times",
            "analysis": "analysis OR grid OR supply shock OR nuclear OR renewables",
            "contradictions": "contrarian OR blackout OR delay OR warning OR bottleneck",
        }
    return {
        "hard_news": "Reuters OR AP OR Bloomberg OR Financial Times",
        "analysis": "analysis OR outlook OR warning",
        "contradictions": "contrarian OR warning OR slowdown OR fraud OR risk",
    }


def fetch_reddit(topic, limit=8):
    url = (
        "https://www.reddit.com/search.json?q="
        + urllib.parse.quote(topic)
        + "&sort=new&t=week&limit="
        + str(limit)
    )
    payload = json.loads(fetch_text(url))
    items = []
    for child in payload.get("data", {}).get("children", []):
        data = child.get("data", {})
        created = datetime.fromtimestamp(data.get("created_utc", 0), tz=timezone.utc)
        if not within_window(created):
            continue
        items.append(
            normalize_entry(
                source=f"Reddit r/{data.get('subreddit', 'unknown')}",
                title=data.get("title", ""),
                url="https://www.reddit.com" + data.get("permalink", ""),
                published_at=created,
                summary=data.get("selftext", "")[:280],
            )
        )
    return items


def fetch_hacker_news(topic, limit=8):
    url = (
        "https://hn.algolia.com/api/v1/search_by_date?query="
        + urllib.parse.quote(topic)
        + "&tags=story&hitsPerPage="
        + str(limit)
    )
    payload = json.loads(fetch_text(url))
    items = []
    for hit in payload.get("hits", []):
        created_raw = hit.get("created_at")
        try:
            created = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
        except Exception:
            created = None
        if created and not within_window(created):
            continue
        url_value = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID', '')}"
        items.append(
            normalize_entry(
                source="Hacker News",
                title=hit.get("title") or hit.get("story_title") or "",
                url=url_value,
                published_at=created,
                summary=hit.get("story_text", "")[:280] if hit.get("story_text") else "",
            )
        )
    return items


def build_source_packet(topic):
    queries = topic_queries(topic)
    packet = {
        "topic": topic,
        "generated_at": iso_now(),
        "window_hours": NEWS_WINDOW_HOURS,
        "hard_news": [],
        "social_sentiment": [],
        "contradictions": [],
    }

    news_pool = []
    news_pool.extend(safe_fetch(fetch_google_news, "Google News hard news", topic, queries["hard_news"], limit=8))
    news_pool.extend(safe_fetch(fetch_google_news, "Google News analysis", topic, queries["analysis"], limit=6))
    social_pool = []
    social_pool.extend(safe_fetch(fetch_reddit, "Reddit", topic, limit=8))
    social_pool.extend(safe_fetch(fetch_hacker_news, "Hacker News", topic, limit=6))
    contradiction_pool = safe_fetch(fetch_google_news, "Google News contradictions", topic, queries["contradictions"], limit=6)

    packet["hard_news"] = dedupe_entries(news_pool)[:10]
    packet["social_sentiment"] = dedupe_entries(social_pool)[:10]
    packet["contradictions"] = dedupe_entries(contradiction_pool)[:6]
    return packet


def dedupe_entries(entries):
    seen = set()
    result = []
    for entry in entries:
        key = (entry["title"].lower(), entry["url"])
        if key in seen or not entry["title"]:
            continue
        seen.add(key)
        result.append(entry)
    return result


def extract_features(packet):
    all_entries = packet["hard_news"] + packet["social_sentiment"] + packet["contradictions"]
    text_scores = [score_text(entry["title"] + " " + entry["summary"]) for entry in all_entries]

    positive = sum(item["positive"] for item in text_scores)
    negative = sum(item["negative"] for item in text_scores)
    hype = sum(item["hype"] for item in text_scores)
    regulation = sum(item["regulation"] for item in text_scores)
    source_count = len(all_entries)
    news_count = len(packet["hard_news"])
    social_count = len(packet["social_sentiment"])
    contradiction_count = len(packet["contradictions"])

    sentiment_balance = safe_div(positive - negative, source_count + 1)
    contradiction_ratio = safe_div(contradiction_count, source_count + 1)
    social_ratio = safe_div(social_count, source_count + 1)
    news_ratio = safe_div(news_count, source_count + 1)
    hype_ratio = safe_div(hype, source_count + 1)
    regulation_ratio = safe_div(regulation, source_count + 1)

    signal_strength = (
        0.22 * news_count
        + 0.14 * social_count
        + 0.11 * contradiction_count
        + 1.8 * sentiment_balance
        + 1.0 * hype_ratio
        - 1.6 * contradiction_ratio
        - 0.9 * regulation_ratio
    )

    forecast_score = clip(50 + signal_strength * 8, 1, 99)
    direction = "up" if forecast_score >= 55 else "down" if forecast_score <= 45 else "sideways"

    return {
        "source_count": source_count,
        "news_count": news_count,
        "social_count": social_count,
        "contradiction_count": contradiction_count,
        "positive_terms": positive,
        "negative_terms": negative,
        "hype_terms": hype,
        "regulation_terms": regulation,
        "sentiment_balance": round(sentiment_balance, 4),
        "contradiction_ratio": round(contradiction_ratio, 4),
        "social_ratio": round(social_ratio, 4),
        "news_ratio": round(news_ratio, 4),
        "hype_ratio": round(hype_ratio, 4),
        "regulation_ratio": round(regulation_ratio, 4),
        "signal_strength": round(signal_strength, 4),
        "forecast_score": round(forecast_score, 2),
        "direction": direction,
    }


def topic_history(history_rows, topic):
    return [row for row in history_rows if row.get("topic") == topic]


def trailing_values(rows, key, window=8):
    values = [float(row.get("features", {}).get(key, 0.0)) for row in rows[-window:]]
    return values


def linear_projection(values):
    if len(values) < 2:
        return values[-1] if values else 50.0
    count = len(values)
    x_mean = (count - 1) / 2
    y_mean = mean(values)
    numerator = 0.0
    denominator = 0.0
    for index, value in enumerate(values):
        dx = index - x_mean
        numerator += dx * (value - y_mean)
        denominator += dx * dx
    slope = numerator / denominator if denominator else 0.0
    return values[-1] + slope


def exponential_smoothing(values, alpha=0.45):
    if not values:
        return 50.0
    estimate = values[0]
    for value in values[1:]:
        estimate = alpha * value + (1 - alpha) * estimate
    return estimate


def weighted_moving_average(values):
    if not values:
        return 50.0
    weights = list(range(1, len(values) + 1))
    total = sum(weight * value for weight, value in zip(weights, values))
    return total / sum(weights)


def momentum_projection(values):
    if not values:
        return 50.0
    if len(values) < 2:
        return values[-1]
    recent_delta = values[-1] - values[-2]
    return values[-1] + recent_delta


def mean_reversion_projection(values):
    if not values:
        return 50.0
    baseline = mean(values)
    return (values[-1] + baseline) / 2


def euclidean_distance(left, right):
    total = 0.0
    for key in ["signal_strength", "sentiment_balance", "social_ratio", "contradiction_ratio", "hype_ratio"]:
        delta = float(left.get(key, 0.0)) - float(right.get(key, 0.0))
        total += delta * delta
    return total ** 0.5


def knn_projection(history_rows, current_features, k=3):
    if len(history_rows) < 2:
        return current_features["forecast_score"]
    pairs = []
    for index in range(len(history_rows) - 1):
        row = history_rows[index]
        future = history_rows[index + 1]
        distance = euclidean_distance(row.get("features", {}), current_features)
        target = float(future.get("features", {}).get("forecast_score", current_features["forecast_score"]))
        pairs.append((distance, target))
    pairs.sort(key=lambda item: item[0])
    nearest = pairs[:k]
    if not nearest:
        return current_features["forecast_score"]
    return mean([target for _, target in nearest])


def run_ml_ensemble(history_rows, current_features):
    scores = trailing_values(history_rows, "forecast_score", window=8)
    scores.append(float(current_features["forecast_score"]))

    model_outputs = {
        "linear_trend": clip(linear_projection(scores), 1, 99),
        "exp_smoothing": clip(exponential_smoothing(scores), 1, 99),
        "weighted_average": clip(weighted_moving_average(scores), 1, 99),
        "momentum": clip(momentum_projection(scores), 1, 99),
        "mean_reversion": clip(mean_reversion_projection(scores), 1, 99),
        "knn_analog": clip(knn_projection(history_rows, current_features), 1, 99),
    }

    ensemble_score = clip(mean(list(model_outputs.values())), 1, 99)
    direction = "up" if ensemble_score >= 55 else "down" if ensemble_score <= 45 else "sideways"
    confidence = clip(40 + len(history_rows) * 4, 40, 90)
    return {
        "models": {name: round(value, 2) for name, value in model_outputs.items()},
        "ensemble_score": round(ensemble_score, 2),
        "direction": direction,
        "confidence": round(confidence, 2),
    }


def build_history_summary(history_rows, current_features, ml_result):
    if not history_rows:
        return "No past runs yet. This is the baseline run, so quantitative trend confidence is still low."

    last_row = history_rows[-1]
    last_features = last_row.get("features", {})
    previous_score = float(last_features.get("forecast_score", current_features["forecast_score"]))
    delta = current_features["forecast_score"] - previous_score

    recent_scores = trailing_values(history_rows, "forecast_score", window=8)
    average_score = mean(recent_scores) if recent_scores else previous_score
    trend_word = "accelerating" if delta > 2 else "slipping" if delta < -2 else "stable"

    return (
        f"Past runs tracked: {len(history_rows)}. "
        f"Current feature score is {current_features['forecast_score']:.2f}, versus {previous_score:.2f} last run "
        f"and {average_score:.2f} average across recent runs. "
        f"Direction looks {trend_word}. "
        f"The ensemble leans {ml_result['direction']} with score {ml_result['ensemble_score']:.2f} "
        f"at confidence {ml_result['confidence']:.2f}%."
    )


def render_ml_snapshot(features, ml_result, history_summary):
    model_lines = "\n".join(f"- {name}: {value}" for name, value in ml_result["models"].items())
    return dedent(
        f"""
        Quant Features
        - source_count: {features['source_count']}
        - news_count: {features['news_count']}
        - social_count: {features['social_count']}
        - contradiction_count: {features['contradiction_count']}
        - sentiment_balance: {features['sentiment_balance']}
        - signal_strength: {features['signal_strength']}
        - base_forecast_score: {features['forecast_score']}
        - base_direction: {features['direction']}

        ML Models
        {model_lines}

        Ensemble
        - score: {ml_result['ensemble_score']}
        - direction: {ml_result['direction']}
        - confidence: {ml_result['confidence']}

        History Summary
        - {history_summary}
        """
    ).strip()


def summarize_history_for_topic(topic):
    rows = topic_history(load_history(), topic)
    if not rows:
        return f"No saved history yet for '{topic}'."

    scores = [float(row.get("features", {}).get("forecast_score", 0.0)) for row in rows]
    ensemble_scores = [float(row.get("ml_result", {}).get("ensemble_score", 0.0)) for row in rows]
    directions = [str(row.get("ml_result", {}).get("direction", "unknown")) for row in rows]
    last_timestamp = rows[-1].get("timestamp", "unknown")

    return dedent(
        f"""
        History Summary for: {topic}
        - total_runs: {len(rows)}
        - latest_run: {last_timestamp}
        - average_feature_score: {mean(scores):.2f}
        - latest_feature_score: {scores[-1]:.2f}
        - average_ensemble_score: {mean(ensemble_scores):.2f}
        - latest_ensemble_score: {ensemble_scores[-1]:.2f}
        - latest_direction: {directions[-1]}
        - score_change_from_first_run: {scores[-1] - scores[0]:.2f}
        """
    ).strip()


def latest_run_summary(topic):
    rows = topic_history(load_history(), topic)
    if not rows:
        return f"No past runs for '{topic}'."
    latest = rows[-1]
    previous = rows[-2] if len(rows) > 1 else None
    latest_features = latest.get("features", {})
    latest_ml = latest.get("ml_result", {})
    if previous:
        prev_score = float(previous.get("ml_result", {}).get("ensemble_score", 0.0))
        delta = float(latest_ml.get("ensemble_score", 0.0)) - prev_score
    else:
        delta = 0.0
    return dedent(
        f"""
        Latest Run Snapshot
        - timestamp: {latest.get('timestamp', 'unknown')}
        - topic: {topic}
        - source_count: {latest_features.get('source_count', 0)}
        - feature_score: {latest_features.get('forecast_score', 0)}
        - ensemble_score: {latest_ml.get('ensemble_score', 0)}
        - ensemble_direction: {latest_ml.get('direction', 'unknown')}
        - delta_vs_previous_ensemble: {delta:.2f}
        """
    ).strip()


def print_dashboard(topic):
    print(f"{C}{BD}Project Dashboard{RS}")
    line(C, "-", 56)
    print(summarize_history_for_topic(topic))
    print()
    print(latest_run_summary(topic))
    print()
    print(f"Metrics CSV: {short_path(CSV_PATH)}")
    print(f"History JSONL: {short_path(HISTORY_PATH)}")
    line(C, "-", 56)
    print()


def render_sources(entries):
    if not entries:
        return "- No fresh sources collected.\n"
    lines = []
    for item in entries:
        published = item["published_at"] or "unknown time"
        summary = f" | {item['summary']}" if item["summary"] else ""
        lines.append(f"- [{item['source']}] {item['title']} ({published}) | {item['url']}{summary}")
    return "\n".join(lines)


def build_system_prompt():
    return dedent(
        """
        You are an Advanced Strategic Prediction Agent.
        Your job is to act as a signal-to-noise filter across world systems. Do not just summarize headlines. Connect dots and predict what happens next in markets, geopolitics, politics, education, science, health, energy, defense, and society.

        Rules:
        - Be blunt, analytical, and specific.
        - Do not use corporate jargon.
        - Use only the provided source packet. If the packet is thin or mixed, say so plainly.
        - Cite source URLs inline in markdown format.
        - Separate weak evidence from strong evidence.
        - Do not claim certainty. Forecasts are conditional.
        - Use the ML snapshot as a quantitative cross-check, not as absolute truth.

        Required output format:
        1. Headline Prediction: One bold sentence on the biggest shift coming.
        2. Probability Score: A percentage and a short reason.
        3. The Momentum: Bullet list.
        4. The Friction: Bullet list.
        5. The Quiet Signal: Bullet list.
        6. The Butterfly Effect: If Event A happens, it triggers Event B in a different sector or region.
        7. Early Warning Sign: One specific thing to watch next week.
        8. Source Notes: A short note on which sources mattered most.
        9. ML Cross-Check: Briefly compare the qualitative read against the ensemble.
        """
    ).strip()


def build_user_prompt(packet, features, ml_result, history_summary):
    return dedent(
        f"""
        Topic: {packet['topic']}
        Search window: last {packet['window_hours']} hours
        Generated at: {packet['generated_at']}

        Phase 1 material:

        Hard News
        {render_sources(packet['hard_news'])}

        Social Sentiment
        {render_sources(packet['social_sentiment'])}

        Contradictions
        {render_sources(packet['contradictions'])}

        Quantitative cross-check
        {render_ml_snapshot(features, ml_result, history_summary)}

        Build a 6-month forecast from this packet.
        """
    ).strip()


def forecast_with_groq(packet, features, ml_result, history_summary, api_key):
    if Groq is None:
        raise RuntimeError(
            "Groq is unavailable in this Python environment. "
            f"Import error: {GROQ_IMPORT_ERROR}. "
            "Try Python 3.11 or 3.12, then run: pip install groq"
        )
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": build_user_prompt(packet, features, ml_result, history_summary)},
        ],
    )
    return response.choices[0].message.content.strip()


def write_report(topic, packet, features, ml_result, history_summary, forecast):
    ensure_reports_dir()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = slugify(topic)
    base = REPORTS_DIR / f"{slug}_{stamp}"

    json_path = base.with_suffix(".json")
    md_path = base.with_suffix(".md")

    json_payload = {
        "topic": topic,
        "packet": packet,
        "features": features,
        "ml_result": ml_result,
        "history_summary": history_summary,
        "forecast": forecast,
    }
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    markdown = dedent(
        f"""
        # FutureFlex Forecast

        Topic: {topic}
        Generated: {format_local_time(datetime.now().astimezone())}

        ## Forecast
        {forecast}

        ## Quant Summary
        {render_ml_snapshot(features, ml_result, history_summary)}

        ## Source Packet

        ### Hard News
        {render_sources(packet['hard_news'])}

        ### Social Sentiment
        {render_sources(packet['social_sentiment'])}

        ### Contradictions
        {render_sources(packet['contradictions'])}
        """
    ).strip() + "\n"
    md_path.write_text(markdown, encoding="utf-8")
    return json_path, md_path


def slugify(value):
    cleaned = []
    for char in value.lower():
        if char.isalnum():
            cleaned.append(char)
        elif char in {" ", "-", "_"}:
            cleaned.append("-")
    slug = "".join(cleaned).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or "forecast"


def resolve_topic(args):
    if args.topic:
        return args.topic
    if args.preset:
        key = args.preset.lower()
        if key not in PRESET_TOPICS:
            raise SystemExit(f"Unknown preset '{args.preset}'. Use one of: {', '.join(PRESET_TOPICS)}")
        return PRESET_TOPICS[key]
    print(f"{C}{BD}Presets:{RS} " + ", ".join(f"{k}={v}" for k, v in PRESET_TOPICS.items()))
    topic = input(f"{B}{BD}Enter topic{RS}: ").strip()
    if not topic:
        raise SystemExit("A topic is required.")
    return topic


def resolve_api_key(args):
    if args.api_key:
        if args.save_key:
            config = load_config()
            config["groq_api_key"] = args.api_key.strip()
            save_config(config)
        return args.api_key.strip()

    if API_KEY_PATH.exists():
        file_key = API_KEY_PATH.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key

    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    config = load_config()
    file_key = str(config.get("groq_api_key", "")).strip()
    if file_key:
        return file_key

    print(f"{Y}No API key found in --api-key, {API_KEY_PATH.name}, GROQ_API_KEY, or {CONFIG_PATH.name}.{RS}")
    print(f"{W}You can save your key in the same folder here:{RS} {API_KEY_PATH}")
    print(f"{W}Paste your free Groq API key below to run the program.{RS}")
    print(f"{DM}Leave it blank to cancel. Use --save-key if you want future runs to remember it.{RS}")
    try:
        entered = getpass(f"{B}{BD}Groq API key{RS}: ").strip()
    except Exception:
        print(f"{Y}Hidden input is not supported in this terminal. Falling back to visible input.{RS}")
        entered = input(f"{B}{BD}Groq API key{RS}: ").strip()
    if not entered:
        raise SystemExit("No API key provided. Exiting.")

    remember = input(f"{Y}Save this key locally for future runs? (y/n){RS}: ").strip().lower()
    if remember in {"y", "yes"}:
        config["groq_api_key"] = entered
        save_config(config)
        print(f"{G}Saved API key to:{RS} {CONFIG_PATH}")
    return entered


def run_cycle(topic, api_key):
    print(f"{Y}Collecting fresh signals for:{RS} {W}{topic}{RS}")
    packet = build_source_packet(topic)
    features = extract_features(packet)
    history_rows = topic_history(load_history(), topic)
    ml_result = run_ml_ensemble(history_rows, features)
    history_summary = build_history_summary(history_rows, features, ml_result)
    hard_news_count = len(packet["hard_news"])
    social_count = len(packet["social_sentiment"])
    contradiction_count = len(packet["contradictions"])
    print(
        f"{DM}Signals collected | hard news: {hard_news_count} | social: {social_count} | contradictions: {contradiction_count}{RS}"
    )
    if not any([hard_news_count, social_count, contradiction_count]):
        raise RuntimeError("No fresh sources were collected. Check network access or try a broader topic.")

    print(
        f"{DM}ML ensemble | score: {ml_result['ensemble_score']} | direction: {ml_result['direction']} | confidence: {ml_result['confidence']}%{RS}"
    )
    print(f"{Y}Generating forecast with Groq...{RS}")
    forecast = forecast_with_groq(packet, features, ml_result, history_summary, api_key)
    json_path, md_path = write_report(topic, packet, features, ml_result, history_summary, forecast)
    append_history(
        {
            "timestamp": iso_now(),
            "topic": topic,
            "features": features,
            "ml_result": ml_result,
            "history_summary": history_summary,
            "report_json": str(json_path),
            "report_markdown": str(md_path),
        }
    )
    append_metrics_csv(topic, features, ml_result)
    print(f"{G}Saved JSON:{RS} {json_path}")
    print(f"{G}Saved Markdown:{RS} {md_path}")
    print(f"{G}Updated CSV:{RS} {CSV_PATH}")
    print()
    print(f"{B}{BD}Latest Forecast{RS}")
    line(B, "-", 60)
    print(forecast)
    line(B, "-", 60)
    print()
    return json_path, md_path


def parse_args():
    parser = argparse.ArgumentParser(description="Continuous future forecast runner.")
    parser.add_argument("--topic", help="Custom topic to forecast.")
    parser.add_argument("--preset", help="Preset topic key.")
    parser.add_argument("--api-key", help="Groq API key.")
    parser.add_argument("--save-key", action="store_true", help="Save the provided API key to local config.")
    parser.add_argument("--interval-minutes", type=int, default=60, help="Minutes between forecast runs.")
    parser.add_argument("--iterations", type=int, default=1, help="Number of forecast cycles. Use 0 for infinite.")
    parser.add_argument("--once", action="store_true", help="Run exactly once and exit.")
    parser.add_argument("--history-summary", action="store_true", help="Show a summary of past runs for the topic and exit.")
    parser.add_argument("--dashboard", action="store_true", help="Show project dashboard for the topic and exit.")
    parser.add_argument("--list-presets", action="store_true", help="List available preset topics and exit.")
    return parser.parse_args()


def main():
    header()
    args = parse_args()
    if args.list_presets:
        for key, value in PRESET_TOPICS.items():
            print(f"{key}: {value}")
        return
    topic = resolve_topic(args)
    if args.dashboard:
        print_dashboard(topic)
        return
    if args.history_summary:
        print(summarize_history_for_topic(topic))
        return
    api_key = resolve_api_key(args)

    iterations = 1 if args.once else args.iterations
    cycle = 0
    while True:
        cycle += 1
        print(f"{C}{BD}Cycle {cycle}{RS} | {format_local_time(datetime.now().astimezone())}")
        try:
            run_cycle(topic, api_key)
        except KeyboardInterrupt:
            print(f"\n{Y}Stopped by user.{RS}")
            return
        except Exception as exc:
            print(f"{R}Cycle failed:{RS} {exc}")

        if iterations and cycle >= iterations:
            break

        sleep_seconds = max(args.interval_minutes, 1) * 60
        next_run = datetime.now().astimezone() + timedelta(seconds=sleep_seconds)
        print(f"{DM}Next run at {format_local_time(next_run)}{RS}\n")
        time.sleep(sleep_seconds)


if __name__ == "__main__":
    main()
