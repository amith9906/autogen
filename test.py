import time
import logging
import httpx
import os
import datetime
import asyncio
import re

from autogen_ext.models.openai import AzureOpenAIChatCompletionClient
from autogen_ext.tools.mcp import McpWorkbench, StdioServerParams
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_agentchat.conditions import TextMentionTermination

# Assuming you have a config module
# from .config import get_settings

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


async def get_quote(
    user_details: str,
    app_url: str,
    username: str,
    password: str,
    state: str,
    lob: str,
    model_client: AzureOpenAIChatCompletionClient
) -> None:
    """
    Main quote workflow that automates insurance quote generation and produces a Playwright script.
    
    Args:
        user_details: User information for the quote
        app_url: URL of the insurance application
        username: Login username
        password: Login password
        state: State for the insurance quote
        lob: Line of Business
        model_client: Azure OpenAI client instance
    """
    
    # Setup HTTP client with SSL verification disabled (use cautiously)
    transport = httpx.AsyncHTTPTransport(verify=False)
    async_client = httpx.AsyncClient(
        transport=transport,
        timeout=httpx.Timeout(30.0, connect=10.0),
        limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
    )
    
    # Setup Playwright MCP server
    server_params = StdioServerParams(
        command="npx",
        args=["@playwright/mcp@latest"]
    )
    
    async with McpWorkbench(server_params) as workbench:
        TODAY_DATE = datetime.datetime.now().strftime("%m-%d-%Y")
        
        # ========== Agent 1: Main Automation Agent ==========
        agent = AssistantAgent(
            name="agent",
            model_client=model_client,
            tools=workbench,
            system_message=(
                "You are an AI automation agent that controls a web app for insurance quotes.\n"
                "Perform the full end-to-end quote flow: login, navigate, fill form fields, handle validation errors, "
                "read and analyze the error messages and fill the proper information.\n\n"
                "Instructions:\n"
                "- Verify the username and password if you're facing error in login\n"
                "- If you get any error message or tooltip 'please fill this field', re-enter the valid username and password again and click on login button\n"
                f"- For any text or label with 'Desired Effective Date' enter or select today's date only ({TODAY_DATE}), do not select the past date\n"
                "- If any one of the carrier is not displaying the premium in dollars, analyze the underwriting error or message shown in the screen, click on edit details\n"
                "- After analyzing, extract the final estimated premium. Once premium or quote result appears, report completion.\n\n"
                f"App URL: {app_url}\n"
                f"Username: {username}\n"
                f"Password: {password}\n"
                f"State: {state}\n"
                f"LOB: {lob}\n"
                f"Date: {TODAY_DATE}\n"
            ),
        )
        
        # ========== Agent 2: Helper/Validation Agent ==========
        helper_agent = AssistantAgent(
            name="helper_agent",
            model_client=model_client,
            tools=workbench,
            system_message=(
                "You are a helper agent that fixes missing or invalid form data during quote automation.\n"
                "When a field error appears, fill it with a valid value, click 'Yes' if required, and revalidate.\n"
                "Confirm completion when the quote result or premium appears."
            ),
        )
        
        # ========== Agent 3: Playwright Script Generator ==========
        script_agent = AssistantAgent(
            name="script_agent",
            model_client=model_client,
            tools=workbench,
            system_message=(
                "You are an expert Playwright automation script generator.\n"
                "Generate only valid runnable JavaScript code inside ```javascript``` fences.\n\n"
                "Requirements:\n"
                "- Import Playwright: import { chromium } from '@playwright/test';\n"
                "- Use async/await syntax.\n"
                "- Launch browser, navigate to the insurance quote site, login, fill data, handle dynamic inputs, and extract premium.\n"
                "- Log the premium and close the browser.\n"
                "- Must be runnable with 'node script.js' or 'npx playwright test script.js'.\n"
                "- Do not output explanations outside code blocks.\n"
            ),
        )
        
        # Setup termination condition
        text_termination = TextMentionTermination("Estimated Quote Number")
        
        # Create team with round-robin chat
        team = RoundRobinGroupChat(
            [agent, helper_agent],
            termination_condition=text_termination
        )
        
        # ========== Helper function to generate and save Playwright script ==========
        async def generate_script_and_report(
            suffix: str,
            premium_value: str = None,
            result_excerpt: str = ""
        ):
            """Generate Playwright script based on automation results"""
            logger.info(f"[ScriptGen] Generating Playwright script ({suffix})...")
            
            try:
                state_val = state.lower()
                lob_val = lob.lower()
                date_str = datetime.datetime.now().strftime("%Y%m%d")
                
                # Setup output directories
                base_dir = "/Users/anagz/Documents/Workspace/IQAutomation/MultiAgent/playwrightScripts"
                os.makedirs(base_dir, exist_ok=True)
                
                script_filename = f"{state_val}_{lob_val}_{date_str}_{suffix}.js"
                report_filename = f"{state_val}_{lob_val}_{date_str}_{suffix}_report.txt"
                script_path = os.path.join(base_dir, script_filename)
                report_path = os.path.join(base_dir, report_filename)
                
                task_prompt = (
                    "Based on the following quote automation result:\n\n"
                    f"{result_excerpt[:1000]}\n\n"
                    "Generate the full runnable Playwright JavaScript automation script replicating the insurance "
                    "quote workflow the main agent performed.\n"
                    "Include navigation, login, field filling, validation handling, and premium extraction.\n"
                    "Output only valid JavaScript code inside ```javascript``` fences."
                )
                
                # Ask the script agent to generate code
                response = await script_agent.run(task=task_prompt)
                playwright_output = response.messages[-1].content if response.messages else ""
                
                logger.debug(f"[ScriptGen] Raw response from script_agent:\n{playwright_output}")
                logger.info(f"[ScriptGen] Received {len(playwright_output)} characters from script_agent")
                
                # Extract JavaScript code
                match = re.search(r"```javascript(.*?)```", playwright_output, re.DOTALL | re.IGNORECASE)
                script_code = match.group(1).strip() if match else playwright_output.strip()
                
                # Validate generated code
                if len(script_code) < 20 or "chromium" not in script_code:
                    logger.warning("[ScriptGen] Incomplete JS code detected. Retrying generation once...")
                    retry_prompt = (
                        "Regenerate a valid Playwright JS script including chromium.launch, page.goto, and premium logging. "
                        "Ensure the script is complete and runnable."
                    )
                    
                    retry = await script_agent.run(task=retry_prompt)
                    retry_output = retry.messages[-1].content if retry.messages else ""
                    logger.debug(f"[ScriptGen] Retry response:\n{retry_output}")
                    
                    match2 = re.search(r"```javascript(.*?)```", retry_output, re.DOTALL | re.IGNORECASE)
                    script_code = match2.group(1).strip() if match2 else retry_output.strip()
                
                # Save JS and report files
                with open(script_path, "w", encoding="utf-8") as f:
                    f.write(script_code)
                
                with open(report_path, "w", encoding="utf-8") as rf:
                    rf.write("Quote Automation Report\n")
                    rf.write("=" * 50 + "\n")
                    rf.write(f"State: {state_val}\n")
                    rf.write(f"LOB: {lob_val}\n")
                    rf.write(f"Premium: {premium_value or 'NOT FOUND'}\n")
                    rf.write(f"Suffix: {suffix}\n")
                    rf.write(f"Generated: {datetime.datetime.now()}\n\n")
                    rf.write("Excerpt:\n")
                    rf.write(result_excerpt[:800] + "\n")
                
                logger.info(f"[ScriptGen] Saved script: {script_path}")
                logger.info(f"[ScriptGen] Saved report: {report_path}")
                
                # Update canonical copy
                canonical_script = os.path.join(base_dir, f"{state_val}_{lob_val}_latest.js")
                with open(canonical_script, "w", encoding="utf-8") as cf:
                    cf.write(script_code)
                logger.info(f"[ScriptGen] Updated canonical copy: {canonical_script}")
                
            except Exception as e:
                logger.error(f"[ScriptGen] Error generating script: {e}", exc_info=True)
        
        # ========== Run the automation workflow ==========
        try:
            logger.info("Starting quote automation workflow...")
            
            # Start the team chat with initial task
            initial_task = (
                f"Navigate to {app_url} and complete the insurance quote workflow for:\n"
                f"State: {state}\n"
                f"LOB: {lob}\n"
                f"User Details: {user_details}\n"
                f"Extract the final estimated premium."
            )
            
            # Run the team
            result = await team.run(task=initial_task)
            
            # Extract results
            final_message = result.messages[-1].content if result.messages else ""
            logger.info(f"Workflow completed. Final message: {final_message[:200]}...")
            
            # Extract premium from results
            premium_match = re.search(r"\$?([\d,]+\.?\d*)", final_message)
            premium_value = premium_match.group(1) if premium_match else None
            
            # Generate Playwright script based on the workflow
            await generate_script_and_report(
                suffix="success",
                premium_value=premium_value,
                result_excerpt=final_message
            )
            
            logger.info("Quote automation workflow completed successfully!")
            
        except Exception as e:
            logger.error(f"Error in quote workflow: {e}", exc_info=True)
            await generate_script_and_report(
                suffix="error",
                premium_value=None,
                result_excerpt=str(e)
            )
        
        finally:
            await async_client.aclose()


# ========== Example Usage ==========
async def main():
    """Example usage of the quote automation system"""
    
    # Setup Azure OpenAI client (adjust parameters as needed)
    model_client = AzureOpenAIChatCompletionClient(
        azure_endpoint="your-azure-endpoint",
        api_key="your-api-key",
        api_version="2024-02-15-preview",
        model="gpt-4",
    )
    
    # Run the quote automation
    await get_quote(
        user_details="John Doe, 30 years old",
        app_url="https://your-insurance-app.com",
        username="your_username",
        password="your_password",
        state="California",
        lob="Auto",
        model_client=model_client
    )


if __name__ == "__main__":
    asyncio.run(main())
