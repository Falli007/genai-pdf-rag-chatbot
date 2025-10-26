"""
Author: Fred [Data, AI, Power BI & Data Engineering]
Project: Automated Web Content Extraction and Document Conversion
Description:
------------
This script automates the process of extracting text content from multiple web pages 
and saving each page's cleaned text into a separate Microsoft Word (.docx) file.

The workflow:
1. Read all URLs from a text file.
2. Fetch each webpage using Python's 'requests' library.
3. Parse the HTML using BeautifulSoup to extract only readable text.
4. Clean and sanitize the extracted text to remove noise, URLs, and unwanted characters.
5. Save each page's content into an individual Word document named after its URL slug.

Libraries used:
---------------
- requests        : For making HTTP requests.
- BeautifulSoup   : For parsing and extracting text from HTML.
- re (regex)      : For text cleaning and pattern matching.
- docx (python-docx) : For writing the output text into Word documents.
"""

# ------------------------------------------------------------
# Import necessary libraries
# ------------------------------------------------------------
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
import re
from docx import Document


# ------------------------------------------------------------
# Step 1: Read URLs from the input text file
# ------------------------------------------------------------
file_path = 'Scrapping\pages_name.txt'  # File containing list of URLs

# Initialize an empty list to store URLs
lists = []

# Read each line from the text file and append it to the list
with open(file_path, 'r') as file:
    for line in file:
        url = line.strip()   # Remove whitespace or newlines
        lists.append(url)

# Optional: Print all loaded URLs for verification
print("URLs loaded successfully:")
print(lists)


# ------------------------------------------------------------
# Step 2: Define helper functions for web scraping
# ------------------------------------------------------------

def fetch_webpage(url):
    """
    Fetch the HTML content of a given webpage.

    Parameters:
        url (str): The webpage URL.

    Returns:
        str: The raw HTML content of the page.
    """
    response = requests.get(url)
    response.raise_for_status()  # Raises an error if request fails
    return response.text


def parse_html(html_content):
    """
    Parse HTML content using BeautifulSoup and extract readable text.

    Parameters:
        html_content (str): The HTML code of a webpage.

    Returns:
        str: Plain text extracted from the HTML.
    """
    soup = BeautifulSoup(html_content, 'html.parser')
    return soup.get_text()  # Extract only visible text content


def clean_text(text):
    """
    Clean and preprocess extracted text.

    Operations performed:
    - Remove excessive whitespace and line breaks.
    - Remove URLs.
    - Remove unwanted special characters (preserve punctuation).

    Parameters:
        text (str): Raw extracted text.

    Returns:
        str: Cleaned and readable text.
    """
    # Normalize spaces and newlines
    text = ' '.join(text.split())

    # Remove embedded URLs
    text = re.sub(r'http\S+', '', text)

    # Remove non-alphanumeric characters (except punctuation)
    text = re.sub(r'[^A-Za-z0-9\s.,!?;:\'\"-]', '', text)

    return text


def write_to_docx(text_content, output_filename):
    """
    Save cleaned text content to a Word (.docx) file.

    Parameters:
        text_content (str): Text content to be saved.
        output_filename (str): Name of the output .docx file.
    """
    doc = Document()  # Create a new Word document

    # Add a document title (optional customization)
    doc.add_heading('Extracted Web Content', level=1)

    # Add the cleaned text as a paragraph
    doc.add_paragraph(text_content)

    # Save the document locally
    doc.save(output_filename)


# ------------------------------------------------------------
# Step 3: Main workflow – Process each URL
# ------------------------------------------------------------
for url in lists:
    try:
        print(f"\n🔹 Processing: {url}")

        # Fetch HTML content
        html_content = fetch_webpage(url)

        # Parse and extract visible text
        page_text = parse_html(html_content)

        # Clean extracted text
        final_text = clean_text(page_text)

        # Generate filename from URL slug (last part of the URL)
        output_filename = url.split('/')[-1].split('#')[0] + '.docx'

        # Write the cleaned text into a Word document
        write_to_docx(final_text, output_filename)

        print(f"✅ Successfully saved: {output_filename}")

    except Exception as e:
        print(f"❌ Error processing {url}: {e}")


# ------------------------------------------------------------
# End of Script
# ------------------------------------------------------------
"""
Notes:
------
- This script can be expanded to combine multiple pages into one master Word file 
  or to store results in a database.
- Always ensure the target website allows scraping by checking its robots.txt policy.
"""
