"""
Reddit Opportunity Scout
========================
A market research tool that connects to Reddit, searches for high-pain-point
discussions, and uses an LLM to analyze which problems can be solved by simple AI tools.

Author: Senior Python Developer
Version: 1.0.0
"""

import json
import re
from typing import Optional

import pandas as pd
import praw
import streamlit as st
from openai import OpenAI

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
MIN_ENGAGEMENT_SCORE = 2
DEFAULT_POST_LIMIT = 25
MAX_POST_LIMIT = 100
MIN_POST_LIMIT = 10

SYSTEM_PROMPT = """You are a critical business analyst specializing in identifying
market opportunities from user complaints and pain points. Your job is to evaluate
Reddit posts and determine if they represent genuine, solvable problems.

BE HIGHLY CRITICAL. Most problems are either:
- Not painful enough (mild inconveniences)
- Not solvable by simple AI tools (require complex integrations, legal changes, etc.)
- Too niche (affect very few people)

Only assign high pain_score (7+) to problems that are:
- Emotionally charged (frustration, anger, desperation evident)
- Time-consuming or costly for the user
- Recurring issues, not one-time problems

Only assign high solvability_score (7+) to problems that could be solved by:
- A simple web app using AI APIs (text generation, summarization, classification)
- Basic automation with LLMs
- Simple data processing with AI assistance

Respond ONLY with a valid JSON object (no markdown, no code blocks) with these exact keys:
{
    "pain_score": <integer 1-10>,
    "solvability_score": <integer 1-10>,
    "suggested_solution": "<1-sentence app/tool idea or 'N/A' if not solvable>",
    "summary": "<1-sentence summary of the user's core complaint>"
}"""

USER_PROMPT_TEMPLATE = """Analyze this Reddit post for business opportunity potential:

TITLE: {title}

BODY: {body}

Remember: Be critical. Most posts should score 4-6. Only exceptional pain points get 7+."""


# -----------------------------------------------------------------------------
# Reddit Data Fetching
# -----------------------------------------------------------------------------
@st.cache_data(ttl=600, show_spinner=False)
def fetch_reddit_posts(
    client_id: str,
    client_secret: str,
    user_agent: str,
    subreddits: list[str],
    query: str,
    limit: int,
) -> list[dict]:
    """
    Fetch posts from Reddit matching the search query across specified subreddits.

    Args:
        client_id: Reddit API client ID
        client_secret: Reddit API client secret
        user_agent: Reddit API user agent string
        subreddits: List of subreddit names to search
        query: Search query string
        limit: Maximum number of posts to fetch per subreddit

    Returns:
        List of dictionaries containing post data

    Raises:
        praw.exceptions.PRAWException: If Reddit API authentication fails
    """
    reddit = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )

    posts = []

    for subreddit_name in subreddits:
        subreddit_name = subreddit_name.strip().lstrip("r/")
        if not subreddit_name:
            continue

        try:
            subreddit = reddit.subreddit(subreddit_name)
            search_results = subreddit.search(query, limit=limit, sort="relevance")

            for post in search_results:
                # Apply heuristic filter: ignore low-engagement posts
                if post.score < MIN_ENGAGEMENT_SCORE:
                    continue

                posts.append({
                    "id": post.id,
                    "title": post.title,
                    "body": post.selftext[:2000] if post.selftext else "",
                    "score": post.score,
                    "num_comments": post.num_comments,
                    "subreddit": subreddit_name,
                    "url": f"https://reddit.com{post.permalink}",
                    "created_utc": post.created_utc,
                })
        except Exception as e:
            st.warning(f"Error fetching from r/{subreddit_name}: {str(e)}")
            continue

    return posts


# -----------------------------------------------------------------------------
# AI Analysis Engine
# -----------------------------------------------------------------------------
def analyze_pain_point(
    client: OpenAI,
    title: str,
    body: str,
    model: str = "gpt-4o-mini",
) -> dict:
    """
    Analyze a Reddit post using OpenAI to evaluate pain point potential.

    Args:
        client: OpenAI client instance
        title: Post title
        body: Post body text
        model: OpenAI model to use for analysis

    Returns:
        Dictionary with pain_score, solvability_score, suggested_solution, summary
    """
    # Truncate body to avoid token limits while keeping meaningful content
    truncated_body = body[:1500] if body else "(No body text)"

    user_prompt = USER_PROMPT_TEMPLATE.format(title=title, body=truncated_body)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=300,
        )

        content = response.choices[0].message.content.strip()

        # Clean up potential markdown code blocks
        content = re.sub(r"^```json\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
        content = content.strip()

        result = json.loads(content)

        # Validate and sanitize response
        return {
            "pain_score": max(1, min(10, int(result.get("pain_score", 5)))),
            "solvability_score": max(1, min(10, int(result.get("solvability_score", 5)))),
            "suggested_solution": str(result.get("suggested_solution", "N/A"))[:200],
            "summary": str(result.get("summary", "Unable to summarize"))[:200],
        }

    except json.JSONDecodeError:
        return {
            "pain_score": 0,
            "solvability_score": 0,
            "suggested_solution": "Error: Invalid AI response",
            "summary": "Error parsing AI response",
        }
    except Exception as e:
        return {
            "pain_score": 0,
            "solvability_score": 0,
            "suggested_solution": f"Error: {str(e)[:50]}",
            "summary": "Analysis failed",
        }


def process_posts_with_ai(
    posts: list[dict],
    openai_api_key: str,
    progress_callback: Optional[callable] = None,
) -> list[dict]:
    """
    Process all posts through AI analysis.

    Args:
        posts: List of post dictionaries from Reddit
        openai_api_key: OpenAI API key
        progress_callback: Optional callback for progress updates

    Returns:
        List of posts enriched with AI analysis
    """
    client = OpenAI(api_key=openai_api_key)
    analyzed_posts = []

    for i, post in enumerate(posts):
        if progress_callback:
            progress_callback(i, len(posts), post["title"][:50])

        analysis = analyze_pain_point(
            client=client,
            title=post["title"],
            body=post["body"],
        )

        analyzed_posts.append({
            **post,
            **analysis,
        })

    return analyzed_posts


# -----------------------------------------------------------------------------
# UI Components
# -----------------------------------------------------------------------------
def render_sidebar() -> dict:
    """
    Render the sidebar configuration panel.

    Returns:
        Dictionary containing all configuration values
    """
    with st.sidebar:
        st.header("Configuration")

        # API Credentials Section
        st.subheader("Reddit API")
        reddit_client_id = st.text_input(
            "Client ID",
            type="password",
            help="Your Reddit app client ID",
        )
        reddit_secret = st.text_input(
            "Client Secret",
            type="password",
            help="Your Reddit app client secret",
        )
        reddit_user_agent = st.text_input(
            "User Agent",
            value="OpportunityScout/1.0",
            help="Identifies your app to Reddit",
        )

        st.divider()

        st.subheader("OpenAI API")
        openai_api_key = st.text_input(
            "API Key",
            type="password",
            help="Your OpenAI API key",
        )

        st.divider()

        # Search Configuration Section
        st.subheader("Search Settings")
        target_subreddits = st.text_input(
            "Target Subreddits",
            value="smallbusiness, Entrepreneur, startups",
            help="Comma-separated list (e.g., smallbusiness, marketing)",
        )

        search_query = st.text_input(
            "Search Query",
            value="struggling with",
            help='Try: "how do I", "hate doing", "frustrated with"',
        )

        post_limit = st.slider(
            "Posts per Subreddit",
            min_value=MIN_POST_LIMIT,
            max_value=MAX_POST_LIMIT,
            value=DEFAULT_POST_LIMIT,
            help="Number of posts to fetch from each subreddit",
        )

        st.divider()

        # Help section
        with st.expander("How to get API keys"):
            st.markdown("""
            **Reddit API:**
            1. Go to [reddit.com/prefs/apps](https://reddit.com/prefs/apps)
            2. Create a new app (script type)
            3. Copy Client ID and Secret

            **OpenAI API:**
            1. Go to [platform.openai.com](https://platform.openai.com)
            2. Create an API key
            """)

    return {
        "reddit_client_id": reddit_client_id,
        "reddit_secret": reddit_secret,
        "reddit_user_agent": reddit_user_agent,
        "openai_api_key": openai_api_key,
        "target_subreddits": [s.strip() for s in target_subreddits.split(",") if s.strip()],
        "search_query": search_query,
        "post_limit": post_limit,
    }


def validate_config(config: dict) -> tuple[bool, str]:
    """
    Validate the configuration settings.

    Args:
        config: Configuration dictionary

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not config["reddit_client_id"]:
        return False, "Please enter your Reddit Client ID in the sidebar."
    if not config["reddit_secret"]:
        return False, "Please enter your Reddit Client Secret in the sidebar."
    if not config["openai_api_key"]:
        return False, "Please enter your OpenAI API Key in the sidebar."
    if not config["target_subreddits"]:
        return False, "Please enter at least one target subreddit."
    if not config["search_query"]:
        return False, "Please enter a search query."
    return True, ""


def render_results_table(df: pd.DataFrame) -> Optional[str]:
    """
    Render the results dataframe with selection capability.

    Args:
        df: DataFrame containing analyzed posts

    Returns:
        Selected post ID if a row is clicked, None otherwise
    """
    # Prepare display dataframe
    display_df = df[[
        "pain_score",
        "solvability_score",
        "subreddit",
        "summary",
        "suggested_solution",
        "url",
    ]].copy()

    display_df.columns = [
        "Pain Score",
        "Solvability",
        "Subreddit",
        "Summary",
        "Suggested Solution",
        "Link",
    ]

    # Format the link column as clickable
    display_df["Link"] = display_df["Link"].apply(lambda x: f"[View Post]({x})")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Pain Score": st.column_config.ProgressColumn(
                min_value=0,
                max_value=10,
                format="%d",
            ),
            "Solvability": st.column_config.ProgressColumn(
                min_value=0,
                max_value=10,
                format="%d",
            ),
            "Link": st.column_config.LinkColumn(display_text="View Post"),
        },
    )

    return None


def render_post_details(posts_df: pd.DataFrame):
    """
    Render expandable details for each post.

    Args:
        posts_df: DataFrame containing all post data
    """
    st.subheader("Post Details")

    for _, row in posts_df.iterrows():
        with st.expander(f"[{row['pain_score']}/10] {row['title'][:80]}..."):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Pain Score", f"{row['pain_score']}/10")
            with col2:
                st.metric("Solvability", f"{row['solvability_score']}/10")
            with col3:
                st.metric("Engagement", f"⬆️ {row['score']} | 💬 {row['num_comments']}")

            st.markdown(f"**Subreddit:** r/{row['subreddit']}")
            st.markdown(f"**Summary:** {row['summary']}")
            st.markdown(f"**Suggested Solution:** {row['suggested_solution']}")
            st.markdown(f"**[View Original Post]({row['url']})**")

            st.divider()

            st.markdown("**Original Post:**")
            st.markdown(f"### {row['title']}")
            if row['body']:
                st.text(row['body'][:2000])
            else:
                st.text("(No body text)")


# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------
def main():
    """Main application entry point."""
    # Page configuration
    st.set_page_config(
        page_title="Reddit Opportunity Scout",
        page_icon="🔍",
        layout="wide",
    )

    # Header
    st.title("🔍 Reddit Opportunity Scout")
    st.markdown(
        "Discover high-pain-point discussions on Reddit and identify opportunities "
        "for AI-powered solutions."
    )

    # Render sidebar and get configuration
    config = render_sidebar()

    # Main content area
    st.divider()

    # Validate configuration
    is_valid, error_msg = validate_config(config)

    if not is_valid:
        st.info(error_msg)
        st.stop()

    # Action button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        find_button = st.button(
            "🚀 Find Opportunities",
            type="primary",
            use_container_width=True,
        )

    # Initialize session state for results
    if "results_df" not in st.session_state:
        st.session_state.results_df = None

    if find_button:
        # Step 1: Fetch Reddit posts
        with st.status("Searching Reddit...", expanded=True) as status:
            st.write(f"Searching {len(config['target_subreddits'])} subreddits...")

            try:
                posts = fetch_reddit_posts(
                    client_id=config["reddit_client_id"],
                    client_secret=config["reddit_secret"],
                    user_agent=config["reddit_user_agent"],
                    subreddits=config["target_subreddits"],
                    query=config["search_query"],
                    limit=config["post_limit"],
                )
            except Exception as e:
                st.error(f"Reddit API Error: {str(e)}")
                st.stop()

            if not posts:
                st.warning("No posts found matching your criteria. Try different subreddits or search terms.")
                st.stop()

            st.write(f"Found {len(posts)} posts matching criteria.")
            status.update(label="Fetched Reddit posts", state="running")

            # Step 2: AI Analysis
            st.write("Analyzing posts with AI...")
            progress_bar = st.progress(0)
            progress_text = st.empty()

            def update_progress(current, total, title):
                progress_bar.progress((current + 1) / total)
                progress_text.text(f"Analyzing ({current + 1}/{total}): {title}...")

            try:
                analyzed_posts = process_posts_with_ai(
                    posts=posts,
                    openai_api_key=config["openai_api_key"],
                    progress_callback=update_progress,
                )
            except Exception as e:
                st.error(f"OpenAI API Error: {str(e)}")
                st.stop()

            progress_bar.empty()
            progress_text.empty()

            # Step 3: Create and sort DataFrame
            df = pd.DataFrame(analyzed_posts)
            df = df.sort_values("pain_score", ascending=False).reset_index(drop=True)

            # Filter out failed analyses
            df = df[df["pain_score"] > 0]

            st.session_state.results_df = df

            status.update(
                label=f"Analysis complete! Found {len(df)} opportunities.",
                state="complete",
            )

    # Display results
    if st.session_state.results_df is not None and not st.session_state.results_df.empty:
        df = st.session_state.results_df

        # Summary metrics
        st.subheader("Summary")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Posts Analyzed", len(df))
        with col2:
            high_pain = len(df[df["pain_score"] >= 7])
            st.metric("High Pain (7+)", high_pain)
        with col3:
            high_solvable = len(df[df["solvability_score"] >= 7])
            st.metric("Highly Solvable (7+)", high_solvable)
        with col4:
            golden = len(df[(df["pain_score"] >= 7) & (df["solvability_score"] >= 7)])
            st.metric("Golden Opportunities", golden)

        st.divider()

        # Filter options
        st.subheader("Results")

        col1, col2 = st.columns(2)
        with col1:
            min_pain = st.slider("Minimum Pain Score", 1, 10, 1)
        with col2:
            min_solvability = st.slider("Minimum Solvability Score", 1, 10, 1)

        filtered_df = df[
            (df["pain_score"] >= min_pain) &
            (df["solvability_score"] >= min_solvability)
        ]

        if filtered_df.empty:
            st.warning("No posts match your filter criteria.")
        else:
            st.markdown(f"*Showing {len(filtered_df)} of {len(df)} posts*")

            # Results table
            render_results_table(filtered_df)

            st.divider()

            # Detailed view
            render_post_details(filtered_df)

            # Export option
            st.divider()
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name="opportunity_scout_results.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
