import os
import sqlite3
import geojson
from rapidfuzz import fuzz
from ftfy import fix_text
from pygeoif import geometry

import numpy as np
import pandas as pd
import operator as op
import re

#___________________________________________________
# Section 0 - Configuration
#___________________________________________________

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
DB_PATH = os.path.join(PROCESSED_DIR, "ttc_delays.db")

service = 'Subway'

STATION_ABBREVIATIONS = {
    "VMC": "VAUGHAN METROPOLITAN CENTRE",
    "VAUGHAN MC": "VAUGHAN METROPOLITAN CENTRE",
    "VAUGHAN METRO CENTRE": "VAUGHAN METROPOLITAN CENTRE",
    "NORTH YORK CTR": "NORTH YORK CENTRE",
    "N YORK CTR": "NORTH YORK CENTRE",
    "CEDARVALE": "EGLINTON WEST",  # Eglinton West station's newer name
    "KILPING": "KIPLING",           # known typo in the raw TTC data
    "LANDOWNE": "LANSDOWNE",        # known typo in the raw TTC data
    "WILSO": "WILSON",              # known typo in the raw TTC data
    "WISLON": "WILSON",             # known typo in the raw TTC data
    "TMU": "DUNDAS",
    "SHEPPARD": "SHEPPARD-YONGE",
    "MAIN": "MAIN STREET",
    "BD": "BLOOR-YONGE",
    "BLOOR": "BLOOR-YONGE"
}

CANONICAL_STATIONS = [
    "VAUGHAN METROPOLITAN CENTRE", "HIGHWAY 407", "PIONEER VILLAGE", "YORK UNIVERSITY",
    "FINCH WEST", "DOWNSVIEW PARK", "SHEPPARD WEST", "WILSON", "YORKDALE",
    "LAWRENCE WEST", "GLENCAIRN", "EGLINTON WEST", "ST CLAIR WEST", "DUPONT",
    "SPADINA", "ST GEORGE", "MUSEUM", "QUEENS PARK", "ST PATRICK", "OSGOODE",
    "ST ANDREW", "UNION", "KING", "QUEEN", "DUNDAS WEST", "DUNDAS", "COLLEGE",
    "WELLESLEY", "BLOOR-YONGE", "ROSEDALE", "SUMMERHILL", "ST CLAIR", "DAVISVILLE",
    "EGLINTON", "LAWRENCE", "YORK MILLS", "SHEPPARD-YONGE", "NORTH YORK CENTRE", "FINCH",
    "KIPLING", "ISLINGTON", "ROYAL YORK", "OLD MILL", "JANE", "RUNNYMEDE",
    "HIGH PARK", "KEELE", "LANSDOWNE", "DUFFERIN", "OSSINGTON", "CHRISTIE",
    "BATHURST", "BAY", "SHERBOURNE", "CASTLE FRANK", "BROADVIEW", "CHESTER",
    "PAPE", "DONLANDS", "GREENWOOD", "COXWELL", "WOODBINE", "MAIN STREET",
    "VICTORIA PARK", "WARDEN", "KENNEDY", "BAYVIEW", "BESSARION", "LESLIE", "DON MILLS",
]

#___________________________________________________
# Load and Clean Files, Save to Database
#___________________________________________________

def get_data(RAW_DIR, tag: str) -> pd.DataFrame: #good
    """Load data in directory with matching tag to a dataframe"""
    for dirpath, _, files in os.walk(RAW_DIR):
        for filename in files:
            if tag.lower() in filename.lower():
                df_path = os.path.join(dirpath, filename)
                df = pd.read_csv(df_path)
    return df


def get_delay_data(RAW_DIR, service: str) -> pd.DataFrame: #good
    """Load TTC delay data in directory to a dataframe"""
    df = get_data(RAW_DIR, service)
    df['Year'] = pd.to_datetime(df['Date']).dt.year
    df['Month'] = pd.to_datetime(df['Date']).dt.month
    df['Day'] = pd.to_datetime(df['Date']).dt.day
    df.drop(df.columns[0], axis=1, inplace=True)
    return df


def get_station_coordinates(RAW_DIR, tag:str) -> pd.DataFrame:
    """Get coordinates for stations from text file in csv format"""
    df = get_data(RAW_DIR, tag)
    df = df[df['stop_desc'].str.contains('Parent', na=False)]
    df = df[['stop_name', 'stop_lat', 'stop_lon']]
    return df


def tag_passenger_delays(delay_codes: pd.DataFrame) -> pd.DataFrame: #good
    passenger_related = [
        'passenger', 'assault', 'injured', 'ill','customer',
        'graffiti','security','patron','robbery'
        ]
    pattern = '|'.join(passenger_related)

    delay_codes['Passenger Related'] = delay_codes['DESCRIPTION'].str.contains(
        pattern, case=False, na=False
    )
    return delay_codes


def check_abbreviations(text: str) -> str:
    """Check abbreviations for exact match"""
    for key, value in STATION_ABBREVIATIONS.items():
        if key in text:
            return value

    return 'UNKNOWN'

def check_station_names(text: str) -> str:
    """Finds earliest station match, prioritizes longer names on ties"""
    potential_matches = {}

    for canonical_station in CANONICAL_STATIONS:
        flag = re.search(r'\b' + re.escape(canonical_station) + r'\b', text)
        if flag:
            potential_matches[canonical_station] = (-flag.start(), len(canonical_station))

    if potential_matches:
        station = max(potential_matches, key=potential_matches.get)
        return station

    return 'UNKNOWN'


def clean_station_name(text: str) -> str:
    """Checks for matches in abbreviations and station names"""
    if not isinstance(text, str) or not text.strip():
        return 'UNKNOWN'

    text = re.sub(r'[^A-Z0-9 -]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    match = check_abbreviations(text)

    if match == 'UNKNOWN':
        match = check_station_names(text)

    return match


def split_crime_df(crime_data: pd.DataFrame): #good
    """Break crime dataset into multiple tables for further cleaning"""
   
    spatial = pd.DataFrame(
        {'Area': crime_data['AREA_NAME'],
         'Geometry': crime_data['geometry'],
         'Population 2025': crime_data['POPULATION_2025']
         }
         )

    crime_data = crime_data.drop(['_id', 'geometry', 'POPULATION_2025'], axis=1)

    crime_rates = crime_data[
        ['AREA_NAME', 'HOOD_ID'] +
        [col for col in crime_data.columns if '_RATE_' in col]
    ]

    crime_counts = crime_data.drop([col for col in crime_data.columns if '_RATE_' in col], axis=1)

    return crime_counts, crime_rates, spatial


def wide_to_long(crime_data: pd.DataFrame) -> pd.DataFrame:
    """Reshape crime data table from wide to long format"""
    result = pd.melt(crime_data, id_vars=['AREA_NAME', 'HOOD_ID'])
    check = result['variable'].str.split('_', n=1, expand=True)

    result['Crime'] = check[0]

    if check.iloc[:,1].str.contains('RATE_').any():
        new = check.iloc[:,1].str.split('_', n=1, expand=True)
        result.rename(columns = {'value': 'Rate'}, inplace=True)
        result['Year'] = new[1]

    else:
        result.rename(columns = {'value': 'Count'}, inplace = True)
        result['Year'] = check[1]

    result = result.drop(['variable'], axis=1)
    result = result.iloc[:, [1, 0, 3, 2, 4]]
    return result


def to_snakecase(column_names: list) -> list:
    """Convert columns to snakecase for sqlite3"""
    snakes = []

    for column_name in column_names:
        column_name = column_name.lower()
        x = column_name.split(' ')
        x = '_'.join(x)
        snakes.append(x)
    return snakes


def clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Fix encoding errors for string columns"""
    string_cols = df.select_dtypes(include = ['object', 'string']).columns

    for col in string_cols:
        if 'code' not in col and 'station' not in col:
            df[col] = df[col].apply(
                lambda x: fix_text(x).strip()
                if isinstance(x, str)
                else x
            )
    return df


def standardize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize strings and column headers of dataframe"""
    column_names = to_snakecase(df.columns)
    df.columns = column_names

    cleaned_text_df = clean_text(df)

    return cleaned_text_df


def innitialize_database(DB_PATH: str):
    """Create database"""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    return sqlite3.connect(DB_PATH)


def load_table(conn: sqlite3.Connection, df: pd.DataFrame, table_name: str):
    """Write dataframe to SQLite table"""
    df.to_sql(table_name, conn, if_exists='replace', index=False)




if __name__ == '__main__':
    delay_df = get_delay_data(RAW_DIR, service)
    delay_df['Original Station'] = delay_df['Station'].copy() # <-------------------------------------------for testing
    delay_df['Station'] = delay_df['Station'].apply(clean_station_name)
    
    codes = tag_passenger_delays(get_data(RAW_DIR, 'code'))
    codes.columns = [col.title() for col in codes.columns] #------------< maybe replace with snakecase function

    delays_w_tags = pd.merge(delay_df, codes, on='Code', how='left')
    delays_w_tags = delays_w_tags[
            [
        'Date', 'Year', 'Month', 'Day', 'Time', 'Original Station', 'Station',
        'Code', 'Passenger Related', 'Description', 'Min Delay',
        'Min Gap', 'Bound', 'Line', 'Vehicle', '_Id'
            ]
        ]

    crime_counts, crime_rates, spatial = split_crime_df(get_data(RAW_DIR, 'crime'))
    crime_counts = wide_to_long(crime_counts)
    crime_rates = wide_to_long(crime_rates)

    station_coords = get_station_coordinates(RAW_DIR, 'stops')
    station_coords['stop_name'] = station_coords['stop_name'].str.upper()

    conn = innitialize_database(DB_PATH)

    dfs = [delays_w_tags, crime_counts, crime_rates, spatial, station_coords]
    table_names = ['delays', 'crime_counts', 'crime_rates', 'spatial', 'station_coords']

    for df, table_name in zip(dfs, table_names):
        final = standardize_df(df)
        load_table(conn, final, table_name)

    conn.commit()
    conn.close()


