import pandas as pd
import re
import io

def clean_html(text):
    """
    Removes HTML tags, scripts, styles, and extra whitespace using regex.
    """
    if not isinstance(text, str):
        return None
    
    # Remove script and style blocks
    text = re.sub(r'<script.*?</script>', '', text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r'<style.*?</style>', '', text, flags=re.IGNORECASE | re.DOTALL)
    
    # Remove HTML comments
    text = re.sub(r'', '', text, flags=re.DOTALL)
    
    # Remove all other HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Decode common HTML entities (simple cases)
    text = text.replace('&nbsp;', ' ')
    text = text.replace('&amp;', '&')
    text = text.replace('&lt;', '<')
    text = text.replace('&gt;', '>')
    text = text.replace('&quot;', '"')
    text = text.replace('&#39;', "'")
    
    # Consolidate whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_with_regex(html_content, url_for_error):
    """
    Extracts title, main body text, and word count using regex.
    """
    try:
        if not isinstance(html_content, str) or html_content.strip() == "":
            return None, None, 0

        # 1. Extract Title
        title = None
        # re.DOTALL makes '.' match newlines
        title_match = re.search(r'<title.*?>(.*?)</title>', html_content, re.IGNORECASE | re.DOTALL)
        if title_match:
            # Clean the extracted title
            title = clean_html(title_match.group(1))

        # 2. Extract Main Body Text (Heuristic)
        body_text = None
        main_block_html = None
        
        # Try <article> tag
        main_match = re.search(r'<article.*?>(.*?)</article>', html_content, re.IGNORECASE | re.DOTALL)
        
        # If no <article>, try <main> tag
        if not main_match:
            main_match = re.search(r'<main.*?>(.*?)</main>', html_content, re.IGNORECASE | re.DOTALL)
        
        # If no <main>, try <body> tag
        if not main_match:
            main_match = re.search(r'<body.*?>(.*?)</body>', html_content, re.IGNORECASE | re.DOTALL)

        if main_match:
            main_block_html = main_match.group(1)
        else:
            # Fallback: use the *entire* HTML string if no main/article/body found
            main_block_html = html_content

        # Clean the selected block
        body_text = clean_html(main_block_html)

        # 3. Get Word Count
        word_count = 0
        if body_text:
            # Find all sequences of non-whitespace characters
            words = re.findall(r'\S+', body_text)
            word_count = len(words)
        else:
            body_text = None # Ensure it's None, not an empty string

        return title, body_text, word_count

    except Exception as e:
        # Catch potential regex errors on very complex/malformed HTML
        print(f"Error parsing (regex) for {url_for_error}: {e}")
        return None, None, 0

def main():
    try:
        # Define input and output filenames
        input_filename = "data.csv"
        output_filename = "extracted_content.csv"

        # Load the dataset
        df = pd.read_csv(input_filename)
        print(f"Successfully loaded {input_filename}.")
        
        # Capture df.info() output to a string buffer
        buf = io.StringIO()
        df.info(buf=buf)
        print("Data Info:")
        print(buf.getvalue())
        
        print("\nData Head (truncated):")
        # Truncate long columns for printing
        df_head_print = df.head().copy()
        if 'html_content' in df_head_print.columns:
            df_head_print['html_content'] = df_head_print['html_content'].apply(
                lambda x: (str(x)[:100] + '...') if pd.notnull(x) else x
            )
        print(df_head_print)


        # Check if 'html_content' column exists and is not empty
        if 'html_content' not in df.columns or df['html_content'].isnull().all():
            print("\n'html_content' column is missing or entirely empty.")
            print("Scraping is not possible in this environment. Stopping.")
            return
        
        # Check for partial data
        if df['html_content'].isnull().any():
            print("\nNote: Some rows have missing 'html_content' and will result in empty output rows.")
            
        print("\n'html_content' column is present. Proceeding with extraction using regex...")
        
        results = []
        
        # Iterate over the DataFrame and apply extraction
        for index, row in df.iterrows():
            url = row['url']
            html = row['html_content']
            
            title, body, w_count = extract_with_regex(html, url)
            
            results.append({
                'url': url,
                'title': title,
                'main_body_text': body,
                'word_count': w_count
            })

        # Create the results DataFrame
        results_df = pd.DataFrame(results)
        
        # Save the full results to CSV
        results_df.to_csv(output_filename, index=False) 
        
        print(f"\nExtraction complete (using regex).")
        
        print("Head of extracted data (truncated):")
        # Truncate long columns for printing
        results_head_print = results_df.head().copy()
        if 'main_body_text' in results_head_print.columns:
            results_head_print['main_body_text'] = results_head_print['main_body_text'].apply(
                lambda x: (str(x)[:100] + '...') if pd.notnull(x) else x
            )
        print(results_head_print)
        
        print(f"\nSuccessfully saved full results to {output_filename}")

    except FileNotFoundError:
        print(f"Error: The file '{input_filename}' was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()