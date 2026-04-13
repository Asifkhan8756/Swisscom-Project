import requests
from bs4 import BeautifulSoup
import json
import pandas as pd


# -----------------------------
# STEP 1: Scrape text
# -----------------------------
def scrape_clean_paragraphs(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)

    soup = BeautifulSoup(response.text, "html.parser")

    
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    
    paragraphs = soup.find_all("p")
    text = " ".join([p.get_text() for p in paragraphs])

    
    text = " ".join(text.split())

    return text


# -----------------------------
# STEP 2: URLs
# -----------------------------
urls = [
    "https://www.swisscom.ch/en/about/sustainability/ethics-corporate-responsibility-governance.html",
    "https://www.swisscom.ch/en/about/governance.html",
    "https://reports.swisscom.ch/en/2025/report/remuneration-report/letter-from-the-chair-ofthecompensationcommittee",
    "https://reports.swisscom.ch/en/2025/report/corporate-governance/1general-principles",
    "https://reports.swisscom.ch/en/2024/report/annual-report/corporate-governance-and-remuneration-report",
    "https://reports.swisscom.ch/en/2023/report/annual-report/corporate-governance-and-remuneration-report",
    "https://www.swisscom.ch/en/about/company/history.html",
    "https://en.wikipedia.org/wiki/Swisscom",
    "https://portersfiveforce.com/blogs/brief-history/swisscom",
    "https://www.swisscom.ch/en/about/company.html",
    "https://www.swisscom.ch/en/about/governance/organisation-and-structure.html",
    "https://www.swisscom.ch/en/about/company/brand.html",
    "https://www.swisscom.ch/en/about/governance/executive-committee-switzerland.html",
    "https://www.swisscom.ch/en/about/governance/annualgeneralmeeting.html",
    "https://www.swisscom.ch/en/about/governance/boardofdirectors.html",
    "https://www.swisscom.ch/en/about/governance/groupexecutiveboard.html",
    "https://www.swisscom.ch/en/about/governance/principles.html",
    "https://www.swisscom.ch/en/about/governance/riskmanagement.html",
    "https://www.swisscom.ch/en/about/governance/riskmanagement/iso-iec-managementsystem.html",
    "https://www.swisscom.ch/en/about/news/public-affairs.html",
    "https://www.swisscom.ch/en/about/investors/annual-result.html"
]


# -----------------------------
# STEP 3: Convert into dataset
# -----------------------------
data = []

for i, url in enumerate(urls):
    print(f"Scraping: {url}")

    raw_text = scrape_clean_paragraphs(url)

    
    clean_text = raw_text[:1500]

    entry = {
        "id": f"swisscom_gov_{i+1:03}",
        "type": "company_info",
        "title": url.split("/")[-1].replace("-", " ").replace(".html", ""),
        "content": clean_text
    }

    data.append(entry)


# -----------------------------
# STEP 4: Save JSON
# -----------------------------
with open("governance_history2_data.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)




# -----------------------------
# STEP 5: Exploratory Data Analysis
# -----------------------------

df = pd.DataFrame(data)

# Dataset size
print("Total entries:", len(df))

# Show sample
print("\nSample data:")
print(df.head())

# Content length
df["content_length"] = df["content"].apply(len)

print("\nContent length stats:")
print(df["content_length"].describe())


print("\nDuplicate entries:", df.duplicated().sum())


df.to_csv("eda_results.csv", index=False)
