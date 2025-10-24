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
            role="tool",
            parts=[
                genai.types.Part.from_function_response(
                    name=fn_name,
                    response={"result": result}
                )
            ]
        )
    else:
        return genai.types.Content(
            role="tool",
            parts=[
                genai.types.Part.from_function_response(
                    name=fn_name,
                    response={"error": f"Unknown function: {fn_name}"}
                )
            ]
        )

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
        response = client.models.generate_content(
            model="gemini-2.0-flash-001",
            contents=messages,
            config=genai.types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[available_functions]
            )
        )
        
        if response.function_calls:
            fn_call = call_function(response.function_calls[0], is_verbose)
            fn_call_response = fn_call.parts[0].function_response.response
            
            if not fn_call_response:
                raise Exception("Error: No function response received")
            elif is_verbose:
                print(f"-> {fn_call_response}")

        print(response.text)
        if is_verbose:
            print("Prompt tokens:", response.usage_metadata.prompt_token_count)
            print("Response tokens:", response.usage_metadata.candidates_token_count)
    else:
        print("Empty input, aborting")
        exit(1)

if __name__ == "__main__":
    main()