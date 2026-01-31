
from phi.agent import Agent
from phi.model.openai import OpenAIChat
from phi.tools.duckduckgo import DuckDuckGo
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class SentimentService:
    def __init__(self):
        # Ensure OPENAI_API_KEY is available in env
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            print("⚠️ OPENAI_API_KEY not found. Sentiment analysis might fail.")

    def get_sentiment_analysis(self, ticker: str, commodity_name: str):
        """
        Runs a team of agents to analyze sentiment and weather with optimized prompts using OpenAI.
        """
        
        # 1. Climate Agent
        climate_agent = Agent(
            name="Climate Intelligence Agent",
            role="Agricultural Meteorologist",
            model=OpenAIChat(id="gpt-5-nano"),
            tools=[DuckDuckGo()],
            instructions=[
                f"Task: Identify weather anomalies for {commodity_name} in USA, Brazil, Argentina.",
                "Timeframe: Last 3 days only.",
                "Output STRICTLY in this format:",
                "- **Region**: [Status] (e.g., 🔴 Worsening / 🟢 Improving) - Short description.",
                "- **Threats**: List specific threats (Drought, Frost).",
                "- **Impact**: High/Medium/Low on production.",
                "Be extremely concise. No intro/outro."
            ],
            show_tool_calls=False,
            markdown=True
        )

        # 2. Market Sentiment Agent
        market_agent = Agent(
            name="Market Sentiment Analyst",
            role="Quant Commodity Trader",
            model=OpenAIChat(id="gpt-5-nano"),
            tools=[DuckDuckGo()],
            instructions=[
                f"Task: Scan news for {commodity_name} supply/demand.",
                "Timeframe: Last 3 days.",
                "Output STRICTLY in this format:",
                "- **Sentiment**: [BULLISH 🐂 / BEARISH 🐻 / NEUTRAL 😐]",
                "- **Drivers**: 3 bullet points max on key drivers (USDA, Geopolitics).",
                "- **Score**: [-1.0 to 1.0]",
                "Be extremely concise. No intro/outro."
            ],
            show_tool_calls=False,
            markdown=True
        )

        # 3. Editor Agent (Consolidator)
        editor_agent = Agent(
            team=[climate_agent, market_agent],
            model=OpenAIChat(id="gpt-5-nano"),
            instructions=[
                f"Create a high-level Dashboard for {commodity_name}.",
                "Output STRICTLY in this format:",
                "### 📡 Executive Dashboard: {commodity_name}",
                "**Final Sentiment Score**: [SCORE] (-1 to 1)",
                "",
                "#### 🌤️ Climate Intel",
                "[Insert Climate Agent Output]",
                "",
                "#### 💹 Market Intel",
                "[Insert Market Agent Output]",
                "",
                "#### 📚 Sources",
                "List links found.",
                "No narrative text. Only data points."
            ],
            show_tool_calls=False,
            markdown=True
        )

        print(f"🤖 Running Sentiment Analysis for {commodity_name}...")
        try:
            # Added timeout handling implicitly via try-except for the run call
            response = editor_agent.run(f"Analyze the current market situation for {commodity_name}.")
            return response.content
        except Exception as e:
            return f"Error retrieving sentiment analysis: {str(e)}"

if __name__ == "__main__":
    service = SentimentService()
    # print(service.get_sentiment_analysis("ZC=F", "Corn"))
