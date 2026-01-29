"""
Venture Factory - Autonomous AI Startup Pipeline
=================================================
An autonomous pipeline that scouts Reddit for high-pain problems, validates
market opportunity, generates product specs, and builds functional prototypes.

Author: Principal AI Architect
Version: 1.0.0
"""

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import praw
import requests
from openai import OpenAI

# =============================================================================
# CONFIGURATION - Set your API keys here or via environment variables
# =============================================================================

REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID", "your_reddit_client_id")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "your_reddit_client_secret")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT", "VentureFactory/1.0")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your_openai_api_key")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")  # Use gpt-4o or gpt-4-turbo for best coding

SERPAPI_KEY = os.getenv("SERPAPI_KEY", "your_serpapi_key")

# Pipeline Configuration
OUTPUT_DIR = "output"
MIN_PAIN_SCORE = 7
MIN_ENGAGEMENT_SCORE = 5
POSTS_PER_SUBREDDIT = 25

# Default subreddits and queries for scouting
DEFAULT_SUBREDDITS = [
    "smallbusiness",
    "Entrepreneur",
    "startups",
    "SaaS",
    "marketing",
]

DEFAULT_QUERIES = [
    "struggling with",
    "hate doing",
    "waste hours on",
    "frustrated with",
    "need help automating",
]


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class Opportunity:
    """Represents a validated business opportunity."""
    id: str
    title: str
    body: str
    subreddit: str
    url: str
    pain_score: int
    solvability_score: int
    summary: str
    proposed_solution: str
    engagement_score: int


@dataclass
class PRD:
    """Product Requirement Document."""
    app_name: str
    app_name_snake: str
    tagline: str
    problem_statement: str
    target_user: str
    key_features: list[str]
    ui_layout: str
    tech_notes: str


@dataclass
class VentureResult:
    """Final output of the pipeline."""
    opportunity: Opportunity
    prd: PRD
    code_path: str
    timestamp: str


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def log(phase: str, message: str, level: str = "INFO"):
    """Print formatted log message."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    icons = {
        "INFO": "ℹ️ ",
        "SUCCESS": "✅",
        "WARNING": "⚠️ ",
        "ERROR": "❌",
        "SCOUT": "🔍",
        "VALIDATE": "🔎",
        "PM": "📋",
        "CODER": "💻",
    }
    icon = icons.get(level, "  ")
    print(f"[{timestamp}] {icon} [{phase}] {message}")


def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        log("SYSTEM", f"Created output directory: {OUTPUT_DIR}/")


def to_snake_case(text: str) -> str:
    """Convert text to snake_case for filenames."""
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', '_', text.strip().lower())
    return text[:50]  # Limit length


def get_openai_client() -> OpenAI:
    """Initialize OpenAI client."""
    return OpenAI(api_key=OPENAI_API_KEY)


def get_reddit_client() -> praw.Reddit:
    """Initialize Reddit client."""
    return praw.Reddit(
        client_id=REDDIT_CLIENT_ID,
        client_secret=REDDIT_CLIENT_SECRET,
        user_agent=REDDIT_USER_AGENT,
    )


# =============================================================================
# PHASE 1: AGENT SCOUT
# =============================================================================

SCOUT_SYSTEM_PROMPT = """You are an elite venture scout analyzing Reddit posts for
startup opportunities. Your job is to identify genuine, high-pain problems that could
be solved by simple AI-powered tools.

BE EXTREMELY CRITICAL. You are looking for "hair on fire" problems - issues so painful
that users would pay to solve them TODAY.

High pain_score (8-10) ONLY for:
- Explicit frustration, anger, or desperation in the language
- Problems that cost significant time (hours/week) or money
- Recurring, frequent issues (not one-time problems)
- Multiple people in comments confirming the same pain

High solvability_score (8-10) ONLY for:
- Problems solvable with a simple web app + AI APIs
- No complex integrations, legal requirements, or hardware needed
- Could be built by a solo developer in 1-2 weeks

Respond with ONLY valid JSON (no markdown):
{
    "pain_score": <1-10>,
    "solvability_score": <1-10>,
    "summary": "<1-sentence problem summary>",
    "proposed_solution": "<specific app idea, e.g., 'AI-powered invoice categorizer for freelancers'>"
}"""


def agent_scout(
    subreddits: list[str] = None,
    queries: list[str] = None,
    limit: int = POSTS_PER_SUBREDDIT,
) -> list[Opportunity]:
    """
    Phase 1: Scout Reddit for high-pain opportunities.

    Args:
        subreddits: List of subreddits to search
        queries: List of search queries
        limit: Max posts per subreddit

    Returns:
        List of Opportunity objects with pain_score > MIN_PAIN_SCORE
    """
    log("SCOUT", "Initializing Reddit scout agent...", "SCOUT")

    subreddits = subreddits or DEFAULT_SUBREDDITS
    queries = queries or DEFAULT_QUERIES

    reddit = get_reddit_client()
    openai_client = get_openai_client()

    raw_posts = []

    # Fetch posts from Reddit
    for subreddit_name in subreddits:
        for query in queries:
            log("SCOUT", f"Searching r/{subreddit_name} for '{query}'...", "SCOUT")

            try:
                subreddit = reddit.subreddit(subreddit_name)
                results = subreddit.search(query, limit=limit // len(queries), sort="relevance")

                for post in results:
                    if post.score >= MIN_ENGAGEMENT_SCORE:
                        raw_posts.append({
                            "id": post.id,
                            "title": post.title,
                            "body": post.selftext[:2000] if post.selftext else "",
                            "subreddit": subreddit_name,
                            "url": f"https://reddit.com{post.permalink}",
                            "score": post.score,
                            "num_comments": post.num_comments,
                        })
            except Exception as e:
                log("SCOUT", f"Error fetching r/{subreddit_name}: {e}", "WARNING")
                continue

    log("SCOUT", f"Fetched {len(raw_posts)} posts, analyzing with AI...", "SCOUT")

    # Deduplicate by post ID
    seen_ids = set()
    unique_posts = []
    for post in raw_posts:
        if post["id"] not in seen_ids:
            seen_ids.add(post["id"])
            unique_posts.append(post)

    log("SCOUT", f"Analyzing {len(unique_posts)} unique posts...", "SCOUT")

    # Analyze each post
    opportunities = []

    for i, post in enumerate(unique_posts):
        try:
            user_prompt = f"""Analyze this Reddit post:

TITLE: {post['title']}

BODY: {post['body'][:1500] if post['body'] else '(No body text)'}

ENGAGEMENT: {post['score']} upvotes, {post['num_comments']} comments"""

            response = openai_client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": SCOUT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=300,
            )

            content = response.choices[0].message.content.strip()
            content = re.sub(r"^```json\s*", "", content)
            content = re.sub(r"\s*```$", "", content)

            analysis = json.loads(content)

            pain_score = int(analysis.get("pain_score", 0))
            solvability_score = int(analysis.get("solvability_score", 0))

            # Only keep high-pain opportunities
            if pain_score >= MIN_PAIN_SCORE:
                opp = Opportunity(
                    id=post["id"],
                    title=post["title"],
                    body=post["body"],
                    subreddit=post["subreddit"],
                    url=post["url"],
                    pain_score=pain_score,
                    solvability_score=solvability_score,
                    summary=analysis.get("summary", ""),
                    proposed_solution=analysis.get("proposed_solution", ""),
                    engagement_score=post["score"],
                )
                opportunities.append(opp)
                log("SCOUT", f"Found high-pain opportunity: {opp.proposed_solution[:50]}...", "SUCCESS")

            # Rate limiting
            if i < len(unique_posts) - 1:
                time.sleep(0.5)

        except json.JSONDecodeError as e:
            log("SCOUT", f"Failed to parse AI response for post {post['id']}", "WARNING")
            continue
        except Exception as e:
            log("SCOUT", f"Error analyzing post {post['id']}: {e}", "WARNING")
            continue

    log("SCOUT", f"Scout complete. Found {len(opportunities)} high-pain opportunities.", "SUCCESS")
    return opportunities


# =============================================================================
# PHASE 2: AGENT VALIDATOR
# =============================================================================

def search_google(query: str, num_results: int = 5) -> list[dict]:
    """
    Search Google using SerpAPI.

    Args:
        query: Search query string
        num_results: Number of results to return

    Returns:
        List of search result dictionaries with title, snippet, link
    """
    url = "https://serpapi.com/search"
    params = {
        "q": query,
        "api_key": SERPAPI_KEY,
        "num": num_results,
        "engine": "google",
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    results = []

    for item in data.get("organic_results", [])[:num_results]:
        results.append({
            "title": item.get("title", ""),
            "snippet": item.get("snippet", ""),
            "link": item.get("link", ""),
        })

    return results


VALIDATOR_SYSTEM_PROMPT = """You are a competitive intelligence analyst. Your job is to
determine if a direct competitor already exists for a proposed software solution.

A DIRECT COMPETITOR means:
- An existing app/software that solves the EXACT same problem
- For the SAME target audience
- Using a SIMILAR approach

NOT a competitor if:
- General-purpose tools that COULD be used (e.g., Excel, Notion)
- Enterprise solutions when the idea targets small business/consumers
- Tools that solve a related but different problem
- The search results are blog posts, tutorials, or discussions (not actual products)

Be GENEROUS to the entrepreneur. Only say YES if there's an obvious, established competitor.

Respond with ONLY: YES or NO
Then on a new line, explain your reasoning in one sentence."""


def agent_validator(opportunity: Opportunity) -> tuple[bool, str]:
    """
    Phase 2: Validate that no direct competitor exists.

    Args:
        opportunity: The opportunity to validate

    Returns:
        Tuple of (is_valid, reason)
    """
    log("VALIDATE", f"Validating: {opportunity.proposed_solution[:60]}...", "VALIDATE")

    # Construct search query
    search_query = f"{opportunity.proposed_solution} app software"

    try:
        # Search Google via SerpAPI
        search_results = search_google(search_query, num_results=5)

        if not search_results:
            log("VALIDATE", "No search results found - market is wide open!", "SUCCESS")
            return True, "No existing solutions found in search results."

        # Format results for LLM analysis
        results_text = "\n".join([
            f"- {r['title']}: {r['snippet']}"
            for r in search_results
        ])

        # Ask LLM to evaluate competition
        openai_client = get_openai_client()

        user_prompt = f"""Proposed Solution: {opportunity.proposed_solution}

Target Problem: {opportunity.summary}

Top Google Search Results for "{search_query}":
{results_text}

Does a DIRECT COMPETITOR already exist?"""

        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": VALIDATOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=150,
        )

        answer = response.choices[0].message.content.strip()
        lines = answer.split("\n")
        verdict = lines[0].strip().upper()
        reason = lines[1] if len(lines) > 1 else "No explanation provided."

        if verdict.startswith("YES"):
            log("VALIDATE", f"Competitor exists: {reason}", "WARNING")
            return False, reason
        else:
            log("VALIDATE", f"Blue ocean validated: {reason}", "SUCCESS")
            return True, reason

    except requests.exceptions.RequestException as e:
        log("VALIDATE", f"SerpAPI error: {e}. Passing through...", "WARNING")
        return True, "Validation skipped due to API error."
    except Exception as e:
        log("VALIDATE", f"Validation error: {e}. Passing through...", "WARNING")
        return True, f"Validation skipped: {str(e)}"


# =============================================================================
# PHASE 3: AGENT PM (Product Manager)
# =============================================================================

PM_SYSTEM_PROMPT = """You are an elite product manager specializing in rapid MVP development.
Your job is to create a minimal but complete Product Requirement Document (PRD) for a
Streamlit-based web application.

CONSTRAINTS:
- MVP only - the smallest possible version that solves the core problem
- Must be buildable in a single Python file
- Use Streamlit for UI
- No external databases - use session_state, CSV files, or JSON
- Can use OpenAI API if AI features are needed
- Target build time: 1-2 hours for a skilled developer

Be specific about UI layout using Streamlit components (st.sidebar, st.columns, st.tabs, etc.)

Respond with ONLY valid JSON:
{
    "app_name": "<catchy product name>",
    "tagline": "<one-line value proposition>",
    "problem_statement": "<2-3 sentences on the problem>",
    "target_user": "<specific user persona>",
    "key_features": ["<feature 1>", "<feature 2>", "<feature 3>"],
    "ui_layout": "<detailed Streamlit UI description>",
    "tech_notes": "<any technical requirements or API needs>"
}"""


def agent_pm(opportunity: Opportunity) -> Optional[PRD]:
    """
    Phase 3: Generate Product Requirement Document.

    Args:
        opportunity: Validated opportunity

    Returns:
        PRD object or None if generation fails
    """
    log("PM", f"Generating PRD for: {opportunity.proposed_solution[:50]}...", "PM")

    openai_client = get_openai_client()

    user_prompt = f"""Create a PRD for this validated opportunity:

PROBLEM: {opportunity.summary}

PROPOSED SOLUTION: {opportunity.proposed_solution}

ORIGINAL CONTEXT (Reddit post):
Title: {opportunity.title}
Body: {opportunity.body[:1000]}

SUBREDDIT: r/{opportunity.subreddit} (indicates target audience)
ENGAGEMENT: {opportunity.engagement_score} upvotes (indicates demand)"""

    try:
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": PM_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=800,
        )

        content = response.choices[0].message.content.strip()
        content = re.sub(r"^```json\s*", "", content)
        content = re.sub(r"\s*```$", "", content)

        data = json.loads(content)

        prd = PRD(
            app_name=data.get("app_name", "Unnamed App"),
            app_name_snake=to_snake_case(data.get("app_name", "unnamed_app")),
            tagline=data.get("tagline", ""),
            problem_statement=data.get("problem_statement", ""),
            target_user=data.get("target_user", ""),
            key_features=data.get("key_features", []),
            ui_layout=data.get("ui_layout", ""),
            tech_notes=data.get("tech_notes", ""),
        )

        log("PM", f"PRD created: {prd.app_name}", "SUCCESS")
        return prd

    except json.JSONDecodeError as e:
        log("PM", f"Failed to parse PRD response: {e}", "ERROR")
        return None
    except Exception as e:
        log("PM", f"PRD generation failed: {e}", "ERROR")
        return None


# =============================================================================
# PHASE 4: AGENT CODER
# =============================================================================

CODER_SYSTEM_PROMPT = """You are an expert Python developer specializing in Streamlit applications.
Your job is to write COMPLETE, EXECUTABLE code based on a Product Requirement Document.

STRICT REQUIREMENTS:
1. Single-file Python application
2. All imports at the top
3. Use Streamlit for all UI
4. Use st.session_state for any state management
5. Use CSV/JSON files for any persistence (not databases)
6. Include proper error handling with try/except
7. Add helpful comments explaining key sections
8. Include a requirements comment at the top listing pip packages needed
9. Make the UI polished and user-friendly
10. If AI features needed, use OpenAI API with a configurable API key input

CODE STRUCTURE:
```python
\"\"\"
App Name - Tagline
Requirements: streamlit, pandas, openai (list all needed packages)
\"\"\"

import ...

# Constants
...

# Helper Functions
...

# Main UI
def main():
    st.set_page_config(...)
    ...

if __name__ == "__main__":
    main()
```

Return ONLY the Python code, no explanations. The code must run without errors."""


def agent_coder(prd: PRD, opportunity: Opportunity) -> Optional[str]:
    """
    Phase 4: Generate executable Streamlit code.

    Args:
        prd: Product Requirement Document
        opportunity: Original opportunity for context

    Returns:
        Path to saved code file, or None if generation fails
    """
    log("CODER", f"Generating code for: {prd.app_name}...", "CODER")

    openai_client = get_openai_client()

    user_prompt = f"""Write complete Python code for this Streamlit app:

APP NAME: {prd.app_name}
TAGLINE: {prd.tagline}

PROBLEM: {prd.problem_statement}

TARGET USER: {prd.target_user}

KEY FEATURES:
{chr(10).join(f'- {f}' for f in prd.key_features)}

UI LAYOUT:
{prd.ui_layout}

TECHNICAL NOTES:
{prd.tech_notes}

ORIGINAL USER PAIN POINT:
"{opportunity.summary}"

Write the complete, production-ready Python code now."""

    try:
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": CODER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=4000,
        )

        code = response.choices[0].message.content.strip()

        # Clean up code if wrapped in markdown
        if code.startswith("```python"):
            code = code[9:]
        elif code.startswith("```"):
            code = code[3:]
        if code.endswith("```"):
            code = code[:-3]
        code = code.strip()

        # Save to file
        ensure_output_dir()
        filename = f"{prd.app_name_snake}.py"
        filepath = os.path.join(OUTPUT_DIR, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(code)

        log("CODER", f"Code saved to: {filepath}", "SUCCESS")
        return filepath

    except Exception as e:
        log("CODER", f"Code generation failed: {e}", "ERROR")
        return None


# =============================================================================
# MAIN PIPELINE ORCHESTRATION
# =============================================================================

def run_pipeline(
    subreddits: list[str] = None,
    queries: list[str] = None,
    max_ventures: int = 3,
    skip_validation: bool = False,
) -> list[VentureResult]:
    """
    Run the complete Venture Factory pipeline.

    Args:
        subreddits: List of subreddits to scout
        queries: List of search queries
        max_ventures: Maximum number of apps to build
        skip_validation: Skip competitor validation (for testing)

    Returns:
        List of VentureResult objects for successfully built apps
    """
    print("\n" + "=" * 60)
    print("🏭 VENTURE FACTORY - Autonomous Startup Pipeline")
    print("=" * 60 + "\n")

    results = []
    ventures_built = 0

    # Phase 1: Scout
    print("\n" + "-" * 40)
    print("PHASE 1: SCOUTING")
    print("-" * 40)

    try:
        opportunities = agent_scout(subreddits, queries)
    except Exception as e:
        log("PIPELINE", f"Scout phase failed: {e}", "ERROR")
        return results

    if not opportunities:
        log("PIPELINE", "No high-pain opportunities found. Try different subreddits/queries.", "WARNING")
        return results

    # Sort by combined score (pain + solvability)
    opportunities.sort(key=lambda x: x.pain_score + x.solvability_score, reverse=True)

    log("PIPELINE", f"Processing top {min(len(opportunities), max_ventures * 2)} opportunities...", "INFO")

    for opp in opportunities:
        if ventures_built >= max_ventures:
            log("PIPELINE", f"Reached max ventures limit ({max_ventures}). Stopping.", "INFO")
            break

        print("\n" + "-" * 40)
        print(f"PROCESSING: {opp.proposed_solution[:50]}...")
        print("-" * 40)

        # Phase 2: Validate
        print("\nPHASE 2: VALIDATING")

        if skip_validation:
            log("VALIDATE", "Validation skipped (testing mode)", "WARNING")
            is_valid = True
        else:
            try:
                is_valid, reason = agent_validator(opp)
            except Exception as e:
                log("VALIDATE", f"Validation error: {e}. Skipping opportunity.", "ERROR")
                continue

        if not is_valid:
            log("PIPELINE", "Competitor found. Moving to next opportunity.", "WARNING")
            continue

        # Phase 3: Product Spec
        print("\nPHASE 3: CREATING PRD")

        try:
            prd = agent_pm(opp)
        except Exception as e:
            log("PM", f"PRD generation error: {e}", "ERROR")
            continue

        if not prd:
            log("PIPELINE", "PRD generation failed. Moving to next opportunity.", "WARNING")
            continue

        # Phase 4: Code Generation
        print("\nPHASE 4: GENERATING CODE")

        try:
            code_path = agent_coder(prd, opp)
        except Exception as e:
            log("CODER", f"Code generation error: {e}", "ERROR")
            continue

        if not code_path:
            log("PIPELINE", "Code generation failed. Moving to next opportunity.", "WARNING")
            continue

        # Success!
        ventures_built += 1
        result = VentureResult(
            opportunity=opp,
            prd=prd,
            code_path=code_path,
            timestamp=datetime.now().isoformat(),
        )
        results.append(result)

        print("\n" + "🎉" * 20)
        log("PIPELINE", f"SUCCESS: Built '{prd.app_name}' -> {code_path}", "SUCCESS")
        print("🎉" * 20 + "\n")

    # Summary
    print("\n" + "=" * 60)
    print("📊 PIPELINE SUMMARY")
    print("=" * 60)
    print(f"   Opportunities Found: {len(opportunities)}")
    print(f"   Apps Built: {len(results)}")

    if results:
        print("\n   Built Apps:")
        for r in results:
            print(f"   • {r.prd.app_name}: {r.code_path}")

    print("=" * 60 + "\n")

    return results


def main():
    """Main entry point with example configuration."""

    # Validate API keys
    missing_keys = []
    if REDDIT_CLIENT_ID == "your_reddit_client_id":
        missing_keys.append("REDDIT_CLIENT_ID")
    if OPENAI_API_KEY == "your_openai_api_key":
        missing_keys.append("OPENAI_API_KEY")
    if SERPAPI_KEY == "your_serpapi_key":
        missing_keys.append("SERPAPI_KEY (optional - validation will be skipped)")

    if missing_keys:
        print("⚠️  Missing API Keys:")
        for key in missing_keys:
            print(f"   - {key}")
        print("\nSet them as environment variables or edit the script directly.\n")

        # Allow running without SerpAPI
        if "OPENAI_API_KEY" in missing_keys or "REDDIT_CLIENT_ID" in missing_keys:
            print("Cannot proceed without Reddit and OpenAI credentials.")
            return

    skip_validation = SERPAPI_KEY == "your_serpapi_key"

    # Run the pipeline
    results = run_pipeline(
        subreddits=["smallbusiness", "Entrepreneur", "startups"],
        queries=["struggling with", "hate doing", "need help with"],
        max_ventures=2,  # Build up to 2 apps per run
        skip_validation=skip_validation,
    )

    if results:
        print("\n✨ Venture Factory complete! Check the 'output/' directory for your apps.")
        print("\nTo run a generated app:")
        print(f"   streamlit run {results[0].code_path}")
    else:
        print("\n😔 No apps were built this run. Try different search terms or subreddits.")


if __name__ == "__main__":
    main()
