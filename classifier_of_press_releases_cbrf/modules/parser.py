import re

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


def edit(df, column_name):
    df[column_name] = df[column_name].replace("\xa0", " ", regex=True)
    df[column_name] = df[column_name].replace(r"\n", "", regex=True)
    df[column_name] = df[column_name].replace("_x000D_", "", regex=True)
    df[column_name] = df[column_name].replace("\r", " ", regex=True)
    df[column_name] = df[column_name].apply(lambda x: x.strip())
    df[column_name] = df[column_name].replace("  ", " ", regex=True)

    filtered_df = remove_trash(df, "text")
    df = parse_date(filtered_df, "date")
    df = classify_key_rate_change_df(df, "text")
    df.reset_index(inplace=True)
    df = df[df["target"] != "Не найдено"].reset_index(drop=True)
    df["target"] = df["target"].shift(1)
    df = df.drop(0).reset_index(drop=True)
    df = df.drop(columns="index")
    df["text"] = df.apply(lambda row: cut_bottom(row).strip(), axis=1)
    df["text"] = df.apply(lambda row: cut_beg(row).strip(), axis=1)

    return df


def remove_trash(df, column_name):

    mask = ~(
        df[column_name].str.contains(
            "Банк России, следуя наилучшим практикам распространения данных", na=False
        )
        | df[column_name].str.contains(
            "целях оперативного информирования пользователей", na=False
        )
        | df[column_name].str.contains("Банк России начинает публиковать на", na=False)
    )

    filtered_df = df[mask]

    return filtered_df


def parse_date(df, column_name):
    month_dict = {
        "января": 1,
        "февраля": 2,
        "марта": 3,
        "апреля": 4,
        "мая": 5,
        "июня": 6,
        "июля": 7,
        "августа": 8,
        "сентября": 9,
        "октября": 10,
        "ноября": 11,
        "декабря": 12,
    }

    def extract_date_parts(date_str):
        try:
            match = re.match(r"(\d{1,2})\s+([а-я]+)\s+(\d{4})\s+года", date_str)
            if match:
                day = int(match.group(1))
                month = month_dict[match.group(2)]
                year = int(match.group(3))
                return year, month, day
            else:
                return None, None, None
        except (KeyError, AttributeError, ValueError):
            return None, None, None

    df[["year", "month", "day"]] = df[column_name].apply(
        lambda x: pd.Series(extract_date_parts(x))
    )

    return df.drop(columns=column_name)


def classify_key_rate_change_df(df, column_name):

    target_values = []

    for text in df[column_name]:
        match = re.search(
            r"(повысить|понизить|снизить|сохранить|оставить)[^\.]+(ключевую|процентную)\s+ставку",
            text.lower(),
        )
        if match:
            action = match.group(1)
            if action == "повысить":
                target_values.append(2)
            elif action == "понизить" or action == "снизить":
                target_values.append(0)
            elif action == "сохранить" or action == "оставить":
                target_values.append(1)
        else:
            target_values.append("Не найдено")

    df["target"] = target_values
    return df


def cut_bottom(row):
    origin = row["text"]
    row = row["text"].lower()
    pattern_1 = r"(?<=\.)[^\.]*\d{1,2}[^\.]+банк\s*россии\s*опубликует\s*резюме"
    pattern_2 = r"(?<=\.)[^\.]*следующее\s*(плановое)?\s*заседание\s*совета\s*директоров\s*банка\s*россии"
    pattern_3 = r"(?<=\.)[^\.]*заявление\s*председателя\s*банка\s*россии\s*по\s*итогам\s*заседания\s*совета\s*директоров\s*банка\s*россии\s*состоится"
    pattern_4 = (
        r"(?<=\.)[^\.]*процентные\s*ставки\s*по\s*основным\s*операциям\s*банка\s*россии"
    )

    substr = re.search(pattern_1, row)
    if substr:
        return origin[0 : substr.span()[0]].strip()
    else:
        substr = re.search(pattern_2, row)
        if substr:
            return origin[0 : substr.span()[0]].strip()
        else:
            substr = re.search(pattern_3, row)
    if substr:
        return origin[0 : substr.span()[0]].strip()
    else:
        substr = re.search(pattern_4, row)
    if substr:
        return origin[0 : substr.span()[0]].strip()
    else:
        return origin.strip()


def cut_beg(row):
    origin = row["text"]
    row = row["text"].lower()
    pattern = r"telegram"
    substr = re.search(pattern, row)
    if substr:
        return origin[substr.span()[1] + 1 :].strip()
    else:
        return origin.strip()


def parse_data():
    press_list = []
    load_more_url = "https://www.cbr.ru/Crosscut/NewsList/LoadMore/84035"
    press_release_links = []

    offset = 0
    max_offset = 200

    for i in range(3):

        try:
            while offset < max_offset:
                params = {
                    "intOffset": "0",
                    "extOffset": str(offset),
                }
                response = requests.get(load_more_url, params=params)
                soup = BeautifulSoup(response.text, "html.parser")
                hrefs = soup.find_all("div", {"class": "previews_item-title"})

                for href in hrefs:
                    a_tag = href.find("a", href=True)
                    if a_tag and a_tag["href"] not in press_release_links:
                        press_release_links.append(a_tag["href"])

                offset += 10

            for url in tqdm(press_release_links, desc="Скачивание пресс-релизов"):
                print("opening..." + url)
                response = requests.get("https://www.cbr.ru/" + url)
                bs = BeautifulSoup(response.text, "html.parser")
                date = bs.find(
                    "div", {"class": "col-md-6 col-12 news-info-line_date"}
                ).get_text()
                text = bs.find_all("div", {"class": "landing-text"})
                press_list.append([date, text[0].get_text()])
            break
        except Exception:
            if i == 2:
                raise ValueError("Error parsing data from cbr.ru.")

    row_data = pd.DataFrame(press_list, columns=["date", "text"])
    row_data = row_data.drop_duplicates()

    return row_data
