import os
from dotenv import load_dotenv
from google import genai
from sys import argv
from functions.get_files_info import (
    schema_get_files_info,
    schema_get_file_content,
    schema_run_python_file,
    schema_write_file,
    get_files_info,
    get_file_content,
    run_python_file,
    write_file
)

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")

def call_function(function_call_part, verbose=False):
    if verbose:
        print(f"Calling function: {function_call_part.name}({function_call_part.args})")
    else:
        print(f" - Calling function: {function_call_part.name}")
    
    fn_dict = {
        "get_files_info": get_files_info,
        "get_file_content": get_file_content,
        "run_python_file": run_python_file,
        "write_file": write_file,
    }
    
    fn_name = function_call_part.name
    
    if fn_name in fn_dict:
        called_fn = fn_dict[function_call_part.name]
        result = called_fn(working_directory="./calculator", **function_call_part.args)
        return genai.types.Content(
            role="user",
            parts=[
                genai.types.Part.from_function_response(
                    name=fn_name,
                    response={"result": result}
                )
            ]
        )
    else:
        return genai.types.Content(
            role="user",
            parts=[
                genai.types.Part.from_function_response(
                    name=fn_name,
                    response={"error": f"Unknown function: {fn_name}"}
                )
            ]
        )

def agent_loop(*, client, system_prompt, available_functions, messages, is_verbose):
    next_messages = []
    response = client.models.generate_content(
        model="gemini-2.0-flash-001",
        contents=messages,
        config=genai.types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[available_functions]
        )
    )

    if response.candidates:
        for cnd in response.candidates:
            if cnd.content and cnd.content.parts:
                next_messages.append(cnd.content)

    if response.function_calls:
        for call in response.function_calls:    
            fn_call = call_function(call, is_verbose)
            fn_call_response = fn_call.parts[0].function_response.response

            if not fn_call_response:
                raise Exception("Error: No function response received")
            elif is_verbose:
                print(f"-> {fn_call_response}")

            next_messages.append(fn_call)

    return response, next_messages

def print_message(msg):
    role = msg.role
    text_parts = [p.text for p in msg.parts if p.text]
    text = "\n".join(text_parts)
    
    fn_responses = [
        f"{p.function_response.name}: {p.function_response.response}"
        for p in msg.parts
        if p.function_response
    ]
    fn_text = "\n".join(fn_responses)

    if role == "user":
        prefix = "User: "
    elif role == "assistant":
        prefix = "Assistant: "
    else:
        prefix = f"{role.capitalize()}: "

    output = ""
    if text:
        output += f"{prefix}{text}\n"
    if fn_text:
        output += f"{prefix}{fn_text}\n"
    if output:
        print(output.strip())


def main():
    client = genai.Client(api_key=api_key)
    is_verbose = False

    if len(argv) >= 2:
        user_prompt = argv[1]
        is_verbose = len(argv) >= 3 and "--verbose" in argv

        if is_verbose:
            print(f"User prompt: {user_prompt}")
            
        system_prompt = """
You are a helpful AI coding agent.

When a user asks a question or makes a request, make a function call plan. You can perform the following operations:

- List files and directories
- Read contents of a file
- Write content to a file
- Run a Python script

All paths you provide should be relative to the working directory. You do not need to specify the working directory in your function calls as it is automatically injected for security reasons.
"""
        available_functions = genai.types.Tool(
            function_declarations=[
                schema_get_files_info,
                schema_get_file_content,
                schema_run_python_file,
                schema_write_file
            ]
        )

        messages = [
            genai.types.Content(role="user", parts=[genai.types.Part(text=user_prompt)]),
        ]
        
        MAX_LOOPS = 20
        for i in range(MAX_LOOPS):
            try:
                response, next_messages = agent_loop(client=client, available_functions=available_functions, system_prompt=system_prompt, messages=messages, is_verbose=is_verbose)
                messages.extend(next_messages)
                
                for msg in next_messages:
                    print_message(msg)
                
                has_function_calls = bool(response.function_calls)
                has_next_messages = bool(next_messages)
                
                if not has_function_calls and not has_next_messages:
                    break
            except Exception as e:
                print(f"Error: {e}")
        
        if is_verbose:
            print("Prompt tokens:", response.usage_metadata.prompt_token_count)
            print("Response tokens:", response.usage_metadata.candidates_token_count)
    else:
        print("Empty input, aborting")
        exit(1)

if __name__ == "__main__":
    main()