import os
import subprocess
from google import genai

def get_entry(dir, file_name):
    path = os.path.join(dir, file_name)
    file_size = os.path.getsize(path)
    is_dir = os.path.isdir(path)
    return f'- {file_name}: file_size={file_size} bytes, is_dir={is_dir}'

def get_parent_abspath(path):
    segments = os.path.abspath(path).split('/')
    parent = '/'.join(segments[:-1])
    return os.path.normpath(parent)
    

def is_path_in_working_dir(working_directiory, directory):
    wd_abs = os.path.abspath(working_directiory)
    dir_abs = os.path.abspath(directory)
    return dir_abs.startswith(wd_abs)

def get_files_info(working_directory, directory="."):
    wd_abs = os.path.abspath(working_directory)
    dir_rel = os.path.join(working_directory, directory)
    dir_abs = os.path.abspath(dir_rel)
    
    if not is_path_in_working_dir(working_directory, dir_abs):
        return f'Error: "{directory}" is not a directory'
    
    if not dir_abs.startswith(wd_abs):
        return f'Error: Cannot list "{directory}" as it is outside the permitted working directory'
    
    try:
        items = os.listdir(dir_abs)
        bullet_list = '\n'.join(map(lambda file: get_entry(dir_abs, file), items))
        return f"Result for '{directory}':\n{bullet_list}"
    except Exception as e:
        return f'Error: {e}'    

MAX_CHARS = 10000
    
def get_file_content(working_directory, file_path):
    file_rel = os.path.join(working_directory, file_path)
    file_abs = os.path.abspath(file_rel)
    
    if not is_path_in_working_dir(working_directory, file_abs):
        return f'Error: Cannot read "{file_path}" as it is outside the permitted working directory'

    if not os.path.isfile(file_abs):
        f'Error: File not found or is not a regular file: "{file_path}"'
        
    try:
        file_content_string = open(file_abs).read()
        if len(file_content_string) > MAX_CHARS:
            overflow = f'[...File "{file_path}" truncated at 10000 characters]'
            return f'{file_content_string}{overflow}'
        return file_content_string
    except Exception as e:
        return f'Error: {e}'
    
def write_file(working_directory, file_path, content):
    file_rel = os.path.join(working_directory, file_path)
    file_abs = os.path.abspath(file_rel)
    
    if not is_path_in_working_dir(working_directory, file_abs):
        return f'Error: Cannot read "{file_path}" as it is outside the permitted working directory'

    try:
        dir = get_parent_abspath(file_abs)
        if not os.path.exists(dir):
            os.makedirs(dir)
        with open(file_abs, 'w') as f:
            f.write(content)
        return f'Successfully wrote to "{file_path}" ({len(content)} characters written)'
    except Exception as e:
        return f'Error: {e}'
    
def run_python_file(working_directory, file_path, args=[]):
    file_rel = os.path.join(working_directory, file_path)
    file_abs = os.path.abspath(file_rel)
    
    if not is_path_in_working_dir(working_directory, file_abs):
        return f'Error: Cannot execute "{file_path}" as it is outside the permitted working directory'
    
    if not os.path.isfile(file_abs):
        return f'Error: File "{file_path}" not found.'
        
    if not file_abs.endswith('.py'):
        return f'Error: "{file_path}" is not a Python file.'
    
    try:
        process_args = ["python", file_abs]
        process_args.extend(args)
        prc = subprocess.run(process_args, cwd=working_directory, timeout=30, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        output = []
        has_stdout = bool(prc.stdout)
        has_stderr = bool(prc.stderr)

        if has_stdout:
            output.append(f"STDOUT: {prc.stdout}")
        if has_stderr:
            output.append(f"STDERR: {prc.stderr}")
        if not has_stdout and not has_stderr:
            output.append("No output produced.")
        if prc.returncode != 0:
            output.append(f'Process exited with code {prc.returncode}')
        return '\n'.join(output)
    except Exception as e:
        return f"Error: executing Python file: {e}"
    
schema_get_files_info = genai.types.FunctionDeclaration(
    name="get_files_info",
    description="Lists files in the specified directory along with their sizes, constrained to the working directory.",
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "directory": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="The directory to list files from, relative to the working directory. If not provided, lists files in the working directory itself.",
            )
        }
    )
)

schema_get_file_content = genai.types.FunctionDeclaration(
    name="get_file_content",
    description="Outputs the contents of a file, constrained to the working directory. Content length is truncated at 10000 characters.",
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "file_path": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Path of the file to read, relative to the working directory.",
            ),
            
        }
    )
)

schema_run_python_file = genai.types.FunctionDeclaration(
    name="run_python_file",
    description="Runs a Python script, constrained to the working directory.",
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "file_path": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Path of the file to read, relative to the working directory.",
            ),
            # Boot.dev tests kept failling because Gemini kept asking for arguments in a follow-up question
            # "args": genai.types.Schema(
            #     type=genai.types.Type.ARRAY,
            #     items=genai.types.Schema(
            #         type=genai.types.Type.STRING
            #     ),
            #     description="Optional array of argument strings to be passed to the Python script"
            # ) 
        },
        required=["file_path"]
    )
)

schema_write_file = genai.types.FunctionDeclaration(
    name="write_file",
    description="Writes contents to a file, constrained to the working directory.",
    parameters=genai.types.Schema(
        type=genai.types.Type.OBJECT,
        properties={
            "file_path": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Path of the file to read, relative to the working directory. If the file exists, it will be overwritten. If the directory doesn't exist, it is created automatically.",
            ),
            "content": genai.types.Schema(
                type=genai.types.Type.STRING,
                description="Contents of the file to be written."
            ) 
        }
    )
)

