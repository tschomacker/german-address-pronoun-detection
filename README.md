# Address Identifier
Tool to identify forms of address. Starting with address pronouns in German.

### Run the address identifier pipeline:
1. Create a Python virtualenv (e.g., `virtualenv --python=python3 .venv`)
2. activate the virtualenv (e.g., `source .venv/bin/activate` or `.venv/Scripts/activate.ps1`)
3. install the requirements via `pip install -r requirements.txt` within in the venv
4. Create or copy csv file into a folder, e.g., `data/input`
5. If the requirements have been installed properly, you can launch `python3 main.py`, which looks at csv-files in `.` 
    - Use `python3 main.py -i example -o example_out` to run with the minimal example data. 
    - Use `python3 main.py --help` to get more information about the script. 
</br>
:warning: If you use in CPU-only mode it is quite computationally expensive and may hinder you from working uninterrupted. 
:information_source: The [ELGEPA](https://github.com/minds-hh/ger-gov-easy-lang.git) data set by [Schomacker et al. 2025](https://doi.org/10.1007/978-3-032-02813-6_20) is already in the right format after you scraped it. Running the script on ELGEPA took me ca. 20 minutes.

### Visualize data
1. `python3 visualize_form_of_address.py faz --output-dir faz_out`

```bash
python main.py \
  --input_folder faz \
  --output_folder faz_out \
  --single_text_variant_name "faz_comment" \
  --simple_text_col "Text" \
  --simple_gold_col "Form of address" \
  --scraping_date_col "Date" \
  --informal_labels "informal" "informal (plural)" \
  --formal_labels "formal" "formal (indirect)" "(formal)" "(formal) indirect" \
  --none_labels "none" "uncertain" \
  --formal_surface_forms "Sie" "Ihnen" "Ihr" "Ihre" "Ihrem" "Ihren" "Ihrer" "Ihres"
```

```bash
python main.py \
  --input_folder faz \
  --output_folder faz_out \
  --single_text_variant_name "faz_comment" \
  --simple_text_col "Text" \
  --simple_gold_col "Form of address" \
  --scraping_date_col "Date" \
  --informal_labels "informal" "informal (plural)" \
  --formal_labels "formal" "formal (indirect)" "(formal)" "(formal) indirect" \
  --none_labels "none" "uncertain"
```

```bash
python main.py \
  --input_folder faz \
  --output_folder faz_out \
  --single_text_variant_name "faz_comment" \
  --simple_text_col "Text" \
  --simple_gold_col "Form of address" \
  --scraping_date_col "Date" \
  --informal_labels "informal" "informal (plural)" \
  --formal_labels "formal" "(formal)"
```
```bash
python main.py \
  --input_folder data/input \
  --output_folder elgepa_out \
  --simple_text_col "simple_text" \
  --normal_text_col "normal_text" \
  --simple_url_col "simple_url" \
  --normal_url_col "normal_url" \
  --scraping_date_col "scraping_date" \
  --single_text_variant_name "simple"
  ```