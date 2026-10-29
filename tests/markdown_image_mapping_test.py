from pdf2epub.markdown_to_html import convert_markdown_to_html


def test_prepared_book_image_path_maps_inside_epub():
    html = convert_markdown_to_html(
        "![Illustration](../../images/page_089_img_001.png)",
        "Book", standalone=False,
        image_mapping={"page_089_img_001.png": "page_089_img_001.png"},
    )
    assert 'src="../images/page_089_img_001.png"' in html
