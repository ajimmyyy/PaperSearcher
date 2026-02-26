import os
import requests
from bs4 import BeautifulSoup

def get_paper_list(conference, year):
    conf_upper = conference.upper()
    filename = f"cache/{conf_upper}_{year}_Accepted_Papers.txt"

    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            titles = [line.strip() for line in f if line.strip()]
        return titles, f"{len(titles)} papers cache in ({filename})"

    url = f"https://openaccess.thecvf.com/{conf_upper}{year}?day=all"
    response = requests.get(url)
    
    if response.status_code != 200:
        return [], f"not found {conf_upper} {year}"
        
    soup = BeautifulSoup(response.text, 'lxml')
    titles = []
    
    for dt in soup.find_all('dt', class_='ptitle'):
        title_tag = dt.find('a')
        if title_tag:
            titles.append(title_tag.text.strip())
            
    if not titles:
        return [], f"Web error. not found data"

    with open(filename, "w", encoding="utf-8") as f:
        for title in titles:
            f.write(title + "\n")
            
    return titles, f"{len(titles)} papapers create cache in ({filename})"

if __name__ == "__main__":
    user_conf = input("input conference (ex CVPR): ").strip()
    user_year = input("input year (ex 2024): ").strip()
    
    if user_conf and user_year:
        titles, msg = get_paper_list(user_conf, user_year)
        print(msg)