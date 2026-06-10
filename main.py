import asyncio
# Import Async PostgreSQL Checkpointer components
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool # Non-blocking connection pool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver # Asynchronous checkpointer
from asynch_graph import *

async def handle_user_request(app, thread_id: str, initial_message: str):
    """Worker task simulating a single user's isolated execution thread."""
    config = {"configurable": {"thread_id": thread_id}}
    initial_input = {
        "messages": [HumanMessage(content=initial_message)],
        "active_agent": "billing_agent"
    }
    
    print(f"[{thread_id}] Starting async stream...")
    # Use .astream() for non-blocking graph step execution
    async for event in app.astream(initial_input, config=config, stream_mode="updates"):
        print(f"[{thread_id}] State Event: {list(event.keys())}")
    print(f"[{thread_id}] Halted / Completed Turn.")

async def main():
    DB_URI = "postgresql://username:password@localhost:5432/agent_database?sslmode=disable"
    
    connection_kwargs = {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row
    }
    
    # 1. Open the asynchronous pool connection
    async with AsyncConnectionPool(conninfo=DB_URI, max_size=10, kwargs=connection_kwargs) as pool:
        
        # 2. Instantiate the asynchronous saver and provision database
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup() 
        
        # 3. Compile the graph with async layers linked
        app = workflow.compile(checkpointer=checkpointer)
        
        # 4. Fire concurrent multi-user request routines simultaneously
        await asyncio.gather(
            handle_user_request(app, "session_user_A", "I want to change the credit card for my billing invoice."),
            handle_user_request(app, "session_user_B", "My webhook is failing with a 500 error on checkout!")
        )

# Execute the asynchronous event loop runtime
if __name__ == "__main__":
    asyncio.run(main())
