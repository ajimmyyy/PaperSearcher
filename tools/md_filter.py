import pandas as pd
import io
import re

def md_table_to_txt(md_string, output_filename="paper_titles.txt"):
    try:
        df = pd.read_csv(
            io.StringIO(md_string), 
            sep=r"\s*\|\s*",
            engine='python',
            header=0
        )
    except Exception as e:
        print("Table no found")
        return
    df = df.dropna(axis=1, how='all')
    df.columns = df.columns.str.strip()

    target_col = None
    for col in df.columns:
        if col.lower() == 'title':
            target_col = col
            break
    
    if not target_col:
        print("No title")
        return

    df = df[~df[target_col].astype(str).str.contains('---')]
    titles = df[target_col].dropna().astype(str).tolist()

    try:
        with open(output_filename, "w", encoding="utf-8") as f:
            for title in titles:
                if title.strip():
                    f.write(title + "\n")

    except IOError as e:
        print(f"Error: {e}")

def read_md_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            return content
    except FileNotFoundError:
        print("Error")
        return None

md_content = read_md_file("README.md")
md_table_to_txt(md_content, "my_paper_list.txt")
