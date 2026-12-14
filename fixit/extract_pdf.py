import re
import csv
from pathlib import Path
from pypdf import PdfReader


def extract_sentences(text):
    """
    Extract complete sentences while preserving ending punctuation.
    Supports ., !, ? and closing quotes/brackets.
    """

    pattern = r'.*?[.!?](?:["\'’”)\]]+)?(?=\s|$)'

    sentences = re.findall(pattern, text)

    return [sentence.strip() for sentence in sentences if sentence.strip()]


def pdfs_to_sentence_csv(pdf_folder, out_path):

    folder = Path(pdf_folder)
    out_path = Path(out_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {folder}")
        return

    with out_path.open("w", encoding="utf-8-sig", newline="") as out_f:

        writer = csv.DictWriter(
            out_f, fieldnames=["pdf_file", "page_number", "header", "sentence"]
        )

        writer.writeheader()

        total_sentences = 0

        for pdf_path in pdf_files:

            reader = PdfReader(pdf_path)

            for page_number, page in enumerate(reader.pages, start=1):

                raw_text = page.extract_text() or ""

                if not raw_text.strip():
                    continue

                # Extract individual lines
                lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

                if not lines:
                    continue

                # Assume first non-empty line is the page header
                header = lines[0]

                # Remaining content is treated as page body
                body = " ".join(lines[1:])

                # Normalize whitespace
                body = re.sub(r"\s+", " ", body).strip()

                # Extract complete sentences
                sentences = extract_sentences(body)

                for sentence in sentences:

                    writer.writerow(
                        {
                            "pdf_file": pdf_path.name,
                            "page_number": page_number,
                            "header": header,
                            "sentence": sentence,
                        }
                    )

                    total_sentences += 1

                print(
                    f"Processed: {pdf_path.name} | "
                    f"Page: {page_number} | "
                    f"Sentences: {len(sentences)}"
                )

    print("\nExtraction completed!")
    print(f"Total sentences: {total_sentences}")
    print(f"Output saved: {out_path}")


if __name__ == "__main__":

    pdfs_to_sentence_csv("data/raw/pdfs", "data/interim/big_sentences.csv")
