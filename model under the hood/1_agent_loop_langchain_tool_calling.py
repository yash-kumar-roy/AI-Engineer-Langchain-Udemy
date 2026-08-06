from dotenv import load_dotenv
load_dotenv()

# from _typeshed import OpenBinaryMode
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10

MODEL = "qwen3.5:4b"


# ------ Tools ------

@tool
def get_product_price(product: str) -> str:
    """Look up the price of a product in a database."""
    print(f"Looking up price for {product}...")
    prices = {'laptop': '$999', 'phone': '$499', 'tablet': '$299'}    # Sample product prices
    return prices .get(product, 0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tier: bronze, silver, gold.
    """
    print(f"Applying {discount_tier} discount to price {price}...")
    discounts = {'bronze': 0.1, 'silver': 0.2, 'gold': 0.3}           # Discount percentages for each tier
    discount = discounts.get(discount_tier, 0)
    return price - (price * discount)

# ----- Agent Loop ------

@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}
    
    llm = init_chat_model(model=MODEL, temperature=0.8, model_provider="ollama")
    llm_with_tools = llm.bind_tools(tools)
    
    print(f"Running agent for question: {question}")
    print('='*60)
    
    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to a product catelog tool"
                " and a discount tool. \n\n"
                "STRICTLY follow the following rules:\n"
                "1. Never guess or assume any product price."
                "You MUST call get_product_price to get the price of a product.\n"
                "2. Only call the apply_discount AFTER you receive the product price from get_product_price. Pass the exact price.\n"
                "Do Not pass a Made-up number."
                "3. Never calculate discount yourself using math."
                "Always use the apply_discount tool to calculate the final price.\n"
                "4. If the user does not specify a discount tier."
                "ask them which tier to use - do NOT assume one."
            )
        ),
        HumanMessage(content=question),
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n---Iteration {iteration}---")
    
        ai_message = llm_with_tools.invoke(messages)
        tools_calls = ai_message.tool_calls
    
        # If not tools calls, this is the final answer.
        if not tools_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content
    
        # Process only the First tool call - force one tool per iteration.
        tool_call = tools_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")
    
        print(f" [Tool Selected] {tool_name} with args: {tool_args}")
    
        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool {tool_name} not found.")
        observation = tool_to_use.invoke(tool_args)
    
        print(f" [Tool Result] {observation}")
        
        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation), tool_call_id=tool_call_id)
            )
    print("Error: Maximum iterations reached without a final answer.")
    return None



if __name__ == "__main__":
    print('Hello langchain Agent (.bind_tools)!')
    print()
    result = run_agent("What is the price of a laptop with a silver discount?")
    # result = run_agent("who is the president of the USA?")
    # NOTE: The above question will fail because the agent is not allowed to answer questions outside of the tools it has access to. It will keep asking for a product name and discount tier until it reaches the max iterations.