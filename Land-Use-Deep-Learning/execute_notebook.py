"""
Notebook executor that runs .ipynb files, populates outputs,
and saves the executed notebook with real results.
"""

import os
import sys
import json
import io
import traceback
import contextlib
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run_notebook(notebook_path, working_dir=None):
    notebook_path = os.path.abspath(notebook_path)
    if working_dir is None:
        working_dir = os.path.dirname(notebook_path)
    
    orig_cwd = os.getcwd()
    os.chdir(working_dir)
    sys.path.insert(0, working_dir)
    
    print(f"Running notebook: {notebook_path}")
    print(f"Working directory: {working_dir}")
    
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    def _display(*args, **kwargs):
        for arg in args:
            print(arg)

    cell_globals = {
        '__name__': '__main__',
        '__file__': notebook_path,
        'display': _display,
    }
    
    exec_count = 1
    for idx, cell in enumerate(nb.get('cells', [])):
        if cell.get('cell_type') != 'code':
            continue
        
        source = "".join(cell.get('source', []))
        if not source.strip():
            continue
        
        print(f"Executing code cell {idx+1}/{len(nb['cells'])}...")
        cell['outputs'] = []
        cell['execution_count'] = exec_count
        
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        
        plt.close('all')
        
        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                exec(source, cell_globals)
        except Exception as e:
            err_msg = traceback.format_exc()
            print(f"Error in cell {idx+1}: {e}")
            print(err_msg)
            cell['outputs'].append({
                'output_type': 'error',
                'ename': type(e).__name__,
                'evalue': str(e),
                'traceback': err_msg.splitlines()
            })
            break
        
        stdout_text = stdout_buf.getvalue()
        stderr_text = stderr_buf.getvalue()
        
        if stdout_text:
            cell['outputs'].append({
                'output_type': 'stream',
                'name': 'stdout',
                'text': [line + '\n' for line in stdout_text.splitlines()]
            })
            print(stdout_text.strip())
            
        if stderr_text:
            cell['outputs'].append({
                'output_type': 'stream',
                'name': 'stderr',
                'text': [line + '\n' for line in stderr_text.splitlines()]
            })
        
        # Check for any figures
        figs = [plt.figure(n) for n in plt.get_fignums()]
        for fig in figs:
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
            cell['outputs'].append({
                'output_type': 'display_data',
                'data': {
                    'image/png': img_b64,
                    'text/plain': ['<Figure size ...>']
                },
                'metadata': {}
            })
        plt.close('all')
        
        exec_count += 1
    
    os.chdir(orig_cwd)
    with open(notebook_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=2)
    print(f"Notebook successfully executed and saved: {notebook_path}")

if __name__ == '__main__':
    if len(sys.argv) > 1:
        nb_path = sys.argv[1]
        run_notebook(nb_path)
    else:
        print("Usage: python execute_notebook.py <path_to_notebook>")
