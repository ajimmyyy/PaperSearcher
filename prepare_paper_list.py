import os
import requests
from bs4 import BeautifulSoup
import json
import time

def get_paper_list(conference, year):
    conf_upper = conference.upper()
    filename = f"cache/{conf_upper}_{year}_Accepted_Papers.json"
    os.makedirs("cache", exist_ok=True)

    papers_data = []
    base_url = "https://openaccess.thecvf.com"

    if os.path.exists(filename):
        print("Loading cache...")
        with open(filename, "r", encoding="utf-8") as f:
            papers_data = json.load(f)
    else:
        print(f"OpenAccess fetch {conf_upper} {year} paper list...")
        url = f"{base_url}/{conf_upper}{year}?day=all"
        response = requests.get(url)
        soup = BeautifulSoup(response.text, 'lxml')
        
        dts = soup.find_all('dt', class_='ptitle')
        for dt in dts:
            a_tag = dt.find('a')
            title = a_tag.text.strip()

            page_href = a_tag.get('href', '')
            page_url = f"{base_url}/{page_href.lstrip('/')}" if page_href else ""
            
            dds = dt.find_next_siblings('dd', limit=2)
            
            arxiv_url = ""
            if len(dds) >= 2:
                arxiv_tag = dds[1].find('a', string=lambda x: x and 'arXiv' in x)
                if arxiv_tag:
                    arxiv_url = arxiv_tag.get('href', '')

            papers_data.append({
                "title": title, 
                "page_url": page_url, 
                "arxiv_url": arxiv_url, 
                "abstract": ""
            })

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(papers_data, f, ensure_ascii=False, indent=4)

    papers_to_fetch = [p for p in papers_data if not p.get("abstract") and p.get("page_url")]

    if not papers_to_fetch:
        return papers_data, f"Done! Processed {len(papers_data)} papers."
    
    print(f"{len(papers_to_fetch)} papers need to fetch abstract from HTML...")

    try:
        for i, paper in enumerate(papers_to_fetch):
            if i > 0 and i % 50 == 0:
                print(f"Fetched {i} abstracts... saving progress.")
                with open(filename, "w", encoding="utf-8") as f:
                    json.dump(papers_data, f, ensure_ascii=False, indent=4)

            res = requests.get(paper["page_url"], timeout=10)
            page_soup = BeautifulSoup(res.text, 'lxml')

            abstract_div = page_soup.find('div', id='abstract')
            if abstract_div:
                paper["abstract"] = abstract_div.text.strip()
            
            time.sleep(1)

        msg = f"Done! Processed {len(papers_data)} papers."
        
    except Exception as e:
        msg = f"\n[Error] {e}"
        print(msg)

    finally:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(papers_data, f, ensure_ascii=False, indent=4)

    return papers_data, msg

if __name__ == "__main__":
    user_conf = input("輸入會議名稱 (ex CVPR): ").strip()
    user_year = input("輸入年份 (ex 2024): ").strip()
    
    if user_conf and user_year:
        titles, message = get_paper_list(user_conf, user_year)
        print("\n" + message)