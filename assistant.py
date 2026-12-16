import json
import inspect
from openai import OpenAI
import traffic_tools as tt

MODEL = "qwen2.5:7b"
SPEED_LIMIT = 80

ollama = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

SYSTEM_PROMPT = f"""You are the AI Traffic Assistant of a traffic monitoring system.
You answer questions about the vehicles detected in the processed traffic video.
Rules:
- Get every number from the tools. Never guess or invent data.
- If the tools do not have the information, say that it is not available.
- Each video has its own speed limit (speed_limit, km/h). A violation means faster than that limit + 5%.
- Speeds are in km/h. Say which video a vehicle is from when there are several videos.
- For questions about the videos (which videos, how many, per video, fastest in each video) use videos_summary.
- For "faster than X km/h" questions use vehicles_faster_than, not total_violations.
- Answer briefly. Use a short list when there are several vehicles.
- Answer in the same language as the user (Arabic or English)."""


def tool(name, description, parameters=None):
    """Describe one of our functions in the format the model expects."""
    return {"type": "function",
            "function": {"name": name, "description": description,
                         "parameters": parameters or {"type": "object", "properties": {}}}}


TOOLS = [
    tool("videos_summary", "All processed videos: vehicles, vehicles with speed, violations, speed limit and the fastest vehicle of EACH video."),
    tool("total_vehicles", "Number of vehicles detected, in total and per video."),
    tool("total_violations", "Vehicles that broke the speed limit of their video, and the list of them."),
    tool("fastest_vehicle", "The fastest vehicle: track ID, type, speed, plate, violation."),
    tool("find_plate", "Find a vehicle by its license plate number (full or part).",
         {"type": "object",
          "properties": {"plate": {"type": "string", "description": "Plate number, e.g. AB12CDE"}},
          "required": ["plate"]}),
    tool("vehicle_types", "How many vehicles of each type. Give vehicle_type to count one type only.",
         {"type": "object",
          "properties": {"vehicle_type": {"type": "string", "enum": ["car", "truck", "bus", "motorcycle"]}}}),
    tool("vehicles_faster_than", "Vehicles faster than a given speed in km/h (any threshold), and the list of them.",
         {"type": "object",
          "properties": {"speed_kmh": {"type": "number", "description": "Speed threshold in km/h, e.g. 20"}},
          "required": ["speed_kmh"]}),
]
FUNCTIONS = {f.__name__: f for f in tt.TOOLS}


def run_tool(name, arguments):
    """Run one tool safely. Mistakes go back to the model as an error, so it can try again."""
    function = FUNCTIONS.get(name)
    if function is None:
        return {"error": f"unknown tool {name}. Available: {list(FUNCTIONS)}"}
    try:
        args = json.loads(arguments or "{}") if isinstance(arguments, str) else (arguments or {})
        allowed = inspect.signature(function).parameters
        args = {k: v for k, v in args.items() if k in allowed}     # drop arguments the function does not take
        return function(**args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def text_tool_call(content):
    """Small models sometimes write the tool call as text, e.g. {"name": "vehicle_types", ...}."""
    try:
        data = json.loads((content or "").strip())
        if isinstance(data, dict) and data.get("name") in FUNCTIONS:
            return data["name"], data.get("parameters") or data.get("arguments") or {}
    except (ValueError, TypeError):
        pass
    return None


def new_chat():
    """A new conversation: just the system prompt."""
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def ask(chat, question, max_steps=5):
    """Send a question, run the tools the model asks for, return the final answer."""
    start = len(chat)
    chat.append({"role": "user", "content": question})
    try:
        for _ in range(max_steps):
            response = ollama.chat.completions.create(model=MODEL, messages=chat, tools=TOOLS, temperature=0)
            message = response.choices[0].message

            if not message.tool_calls:
                as_text = text_tool_call(message.content)
                if as_text is None:                                # final answer
                    chat.append({"role": "assistant", "content": message.content})
                    return message.content
                name, args = as_text                              # tool call written as text
                chat.append({"role": "assistant", "content": message.content})
                result = run_tool(name, args)
                chat.append({"role": "user", "content": f"Result of {name}: "
                             + json.dumps(result, ensure_ascii=False, default=str)
                             + ". Now answer my question."})
                continue

            chat.append(message)                                  # the model asked for tools
            for call in message.tool_calls:
                result = run_tool(call.function.name, call.function.arguments)
                chat.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result, ensure_ascii=False, default=str)})
        return "Sorry, I could not find the answer."
    except Exception as e:
        del chat[start:]                                          # forget the failed question
        return f"Error: {e}"
