import os
import requests
from bs4 import BeautifulSoup
import json
import time
import re
import arxiv

def get_paper_list(conference, year):
    conf_upper = conference.upper()
    filename = f"cache/{conf_upper}_{year}_Accepted_Papers.json"
    os.makedirs("cache", exist_ok=True)

    papers_data = []
    
    if os.path.exists(filename):
        print("loading cache...")
        with open(filename, "r", encoding="utf-8") as f:
            papers_data = json.load(f)
    else:
        print(f"OpenAccess fetch {conf_upper} {year} paper list...")
        url = f"https://openaccess.thecvf.com/{conf_upper}{year}?day=all"
        response = requests.get(url)
        soup = BeautifulSoup(response.text, 'lxml')
        
        dts = soup.find_all('dt', class_='ptitle')
        for dt in dts:
            title = dt.find('a').text.strip()
            dds = dt.find_next_siblings('dd', limit=2)
            
            arxiv_url = ""
            if len(dds) >= 2:
                arxiv_tag = dds[1].find('a', string=lambda x: x and 'arXiv' in x)
                if arxiv_tag:
                    arxiv_url = arxiv_tag.get('href', '')

            papers_data.append({"title": title, "arxiv_url": arxiv_url, "abstract": ""})

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(papers_data, f, ensure_ascii=False, indent=4)

    missing_map = {}
    for paper in papers_data:
        if paper.get("arxiv_url") and not paper.get("abstract"):
            match = re.search(r'(\d{4}\.\d{4,5})', paper["arxiv_url"])
            if match:
                aid = match.group(1)
                missing_map[aid] = paper

    arxiv_ids_to_fetch = list(missing_map.keys())

    if not arxiv_ids_to_fetch:
        return papers_data, f"Done! Processed {len(papers_data)} papers."
    
    print(f"{len(arxiv_ids_to_fetch)} need to fetch abstract")

    client = arxiv.Client()
    batch_size = 50
    
    try:
        for i in range(0, len(arxiv_ids_to_fetch), batch_size):
            batch = arxiv_ids_to_fetch[i : i + batch_size]

            print(f"arXiv API No.{i//batch_size + 1} batch ...")
            
            search = arxiv.Search(id_list=batch)
            results = client.results(search)

            for r in results:
                raw_id = r.get_short_id().split('v')[0]
                if raw_id in missing_map:
                    missing_map[raw_id]["abstract"] = r.summary.strip()

            with open(filename, "w", encoding="utf-8") as f:
                json.dump(papers_data, f, ensure_ascii=False, indent=4)
                
            time.sleep(2)

        msg = f"Done! Processed {len(papers_data)} papers."
        
    except Exception as e:
        msg = f"\n[Error] {e}"
        print(msg)

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(papers_data, f, ensure_ascii=False, indent=4)

    return papers_data, msg

if __name__ == "__main__":
    user_conf = input("輸入會議名稱 (ex CVPR): ").strip()
    user_year = input("輸入年份 (ex 2024): ").strip()
    
    if user_conf and user_year:
        titles, message = get_paper_list(user_conf, user_year)
        print("\n" + message)