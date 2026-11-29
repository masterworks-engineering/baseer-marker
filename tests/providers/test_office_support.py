"""Self-contained Office regressions; no datasets, models, or OCR server."""

from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from bs4 import BeautifulSoup

from marker.providers.document import DocumentProvider
from marker.providers.powerpoint import PowerPointProvider
from marker.providers.registry import provider_from_ext, provider_from_filepath

pytestmark = pytest.mark.cpu


def make_docx(path, *, page_break=False):
    """A small valid OOXML document, generated without python-docx."""
    paragraphs = """<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Word heading</w:t></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>Formatted paragraph and table follow.</w:t></w:r></w:p>"""
    if page_break:
        paragraphs += '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
    paragraphs += """<w:p><w:r><w:t>Second section</w:t></w:r></w:p>
    <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Cell Alpha</w:t></w:r></w:p></w:tc>
    <w:tc><w:p><w:r><w:t>Cell Beta</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"""
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
        <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
        <Default Extension="xml" ContentType="application/xml"/>
        <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
        </Types>""",
        )
        archive.writestr(
            "_rels/.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
        <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
        </Relationships>""",
        )
        archive.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{paragraphs}</w:body></w:document>',
        )
        archive.writestr(
            "word/styles.xml",
            """<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
        <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style></w:styles>""",
        )
        archive.writestr(
            "word/_rels/document.xml.rels",
            """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
        <Relationship Id="styles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
        </Relationships>""",
        )
    return path


def make_pptx(path, *, blank_slide=False):
    from pptx import Presentation
    from pptx.util import Inches

    deck = Presentation()
    first = deck.slides.add_slide(deck.slide_layouts[1])
    first.shapes.title.text = "First slide"
    first.placeholders[1].text = "Only first-slide content."
    if blank_slide:
        deck.slides.add_slide(deck.slide_layouts[6])
    last = deck.slides.add_slide(deck.slide_layouts[1])
    last.shapes.title.text = "Last slide"
    table = last.shapes.add_table(
        2, 2, Inches(1), Inches(3), Inches(6), Inches(1)
    ).table
    table.cell(0, 0).text = "Slide table"
    table.cell(1, 1).text = "Final cell"
    deck.save(path)
    return path


def page_text(provider, page):
    return "\n".join(line.raw_text for line in provider.get_page_lines(page))


def test_docx_page_breaks_headings_and_tables(tmp_path):
    source = make_docx(tmp_path / "report.DOCX", page_break=True)
    assert provider_from_ext(source) is DocumentProvider
    assert provider_from_filepath(str(source)) is DocumentProvider
    with DocumentProvider(str(source), {"pdftext_workers": 1}) as provider:
        temporary = Path(provider.temp_pdf_path)
        assert len(provider) == 2
        assert "Word heading" in page_text(provider, 0)
        assert "Second section" not in page_text(provider, 0)
        assert "Second section" in page_text(provider, 1)
        assert "Cell Alpha" in page_text(provider, 1)
        assert "Cell Beta" in page_text(provider, 1)
    assert not temporary.exists()


@pytest.mark.parametrize("blank_slide", [False, True])
def test_pptx_keeps_one_page_per_slide_and_slide_numbers(tmp_path, blank_slide):
    source = make_pptx(tmp_path / "slides.PPTX", blank_slide=blank_slide)
    assert provider_from_ext(source) is PowerPointProvider
    assert provider_from_filepath(str(source)) is PowerPointProvider
    config = {"pdftext_workers": 1, "include_slide_number": True}
    with PowerPointProvider(str(source), config) as provider:
        temporary = Path(provider.temp_pdf_path)
        assert len(provider) == (3 if blank_slide else 2)
        assert "First slide" in page_text(provider, 0)
        assert "Last slide" not in page_text(provider, 0)
        assert "Slide 1" in page_text(provider, 0)
        last = len(provider) - 1
        assert "Last slide" in page_text(provider, last)
        assert "Slide table" in page_text(provider, last)
        assert "Final cell" in page_text(provider, last)
    assert not temporary.exists()


def test_blank_slide_keeps_its_page_without_slide_number(tmp_path):
    source = make_pptx(tmp_path / "slides.pptx", blank_slide=True)
    with PowerPointProvider(str(source), {"pdftext_workers": 1}) as provider:
        assert len(provider) == 3
        assert not page_text(provider, 1).strip()


def test_pptx_run_formatting_line_breaks_and_merged_cells():
    from pptx import Presentation
    from pptx.util import Inches

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(1))
    paragraph = box.text_frame.paragraphs[0]
    run = paragraph.add_run()
    run.text = "Bold & safe"
    run.font.bold = True
    paragraph.add_line_break()
    run = paragraph.add_run()
    run.text = "Italic"
    run.font.italic = True
    provider = object.__new__(PowerPointProvider)
    html = provider._handle_text(box)
    assert "<strong>Bold &amp; safe</strong><br><em>Italic</em>" in html
    shape = slide.shapes.add_table(2, 3, Inches(1), Inches(3), Inches(6), Inches(1))
    shape.table.cell(0, 0).merge(shape.table.cell(0, 1))
    shape.table.cell(0, 0).text = "Merged\nTwo lines"
    table = BeautifulSoup(provider._handle_table(shape), "html.parser")
    assert table.td["colspan"] == "2"
    assert len(table.find_all("tr")[0].find_all("td")) == 2
    assert table.td.find("br") is not None


@pytest.mark.parametrize("load_in_processor", [False, True])
def test_docx_temporary_pdf_lives_through_processing_and_image_rendering(
    tmp_path, monkeypatch, load_in_processor
):
    from marker.settings import settings
    monkeypatch.setattr(settings, "MODEL_BACKEND", "chandra")
    from marker.converters.pdf import PdfConverter
    from marker.remote.schema import LayoutBox, LayoutResult
    monkeypatch.setattr("marker.converters.download_font", lambda: None)
    source = make_docx(tmp_path / "report.docx")

    def layout(images):
        return [
            LayoutResult(
                image_bbox=[0, 0, *image.size],
                bboxes=[
                    LayoutBox(
                        polygon=[[10, 10], [100, 10], [100, 100], [10, 100]],
                        label="Picture",
                        raw_label="Image",
                        position=0,
                    )
                ],
            )
            for image in images
        ]

    converter = PdfConverter(
        {"layout_model": Mock(side_effect=layout), "recognition_model": Mock()},
        processor_list=[],
        config={"mode": "balanced", "disable_ocr": True, "pdftext_workers": 1},
    )

    def processor(document):
        assert Path(document.filepath).is_file()
        if load_in_processor:
            assert document.pages[0].get_image(highres=True) is not None

    converter.processor_list = [processor]
    document = converter.build_document(str(source))
    assert not Path(document.filepath).exists()
    rendered = converter.resolve_dependencies(converter.renderer)(document)
    assert rendered.images


@pytest.mark.parametrize(
    "provider,extension", [(DocumentProvider, ".docx"), (PowerPointProvider, ".pptx")]
)
def test_office_conversion_failure_cleans_temporary_pdf(
    tmp_path, monkeypatch, provider, extension
):
    source = tmp_path / ("broken" + extension)
    source.write_bytes(b"not an office document")
    temporary_paths = []
    import tempfile

    original = tempfile.NamedTemporaryFile

    def track(*args, **kwargs):
        temporary = original(*args, **kwargs)
        temporary_paths.append(Path(temporary.name))
        return temporary

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", track)
    with pytest.raises((ValueError, RuntimeError)):
        provider(str(source))
    assert temporary_paths
    assert all(not path.exists() for path in temporary_paths)


@pytest.mark.parametrize("extension", ["docx", "pptx"])
def test_office_files_use_full_chandra_pipeline(tmp_path, monkeypatch, extension):
    from marker.settings import settings
    monkeypatch.setattr(settings, "MODEL_BACKEND", "chandra")
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.remote.chandra import ChandraClient
    monkeypatch.setattr("marker.converters.download_font", lambda: None)
    raw = '<div data-label="Text" data-bbox="100,100,900,400"><p>Office OCR result.</p></div>'
    generate = Mock(return_value=raw)
    monkeypatch.setattr(ChandraClient, "generate", generate)
    source = tmp_path / ("report." + extension)
    if extension == "docx":
        make_docx(source, page_break=True)
    else:
        make_pptx(source)
    converter = PdfConverter(
        create_model_dict(),
        config={
            "mode": "balanced",
            "force_ocr": True,
            "paginate_output": True,
            "disable_tqdm": True,
        },
    )
    rendered = converter(str(source))
    assert converter.page_count == 2
    assert rendered.markdown.count("Office OCR result.") == 2
    assert "{0}" in rendered.markdown and "{1}" in rendered.markdown
    assert generate.call_count == 2
