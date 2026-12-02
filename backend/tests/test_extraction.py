"""Small synthetic format fixtures; no model or private uploaded files."""
import zipfile

import pytest

from app import rag


@pytest.mark.parametrize("extension", [".pdf", ".docx", ".csv"])
def test_supported_formats_extract_actual_text(tmp_path, extension):
    path = tmp_path / ("sample" + extension)
    if extension == ".csv":
        path.write_text('product,warranty\nAurora,"24 months"\n', encoding="utf-8")
    elif extension == ".docx":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", '<?xml version="1.0"?><w:document '
                'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t>Warranty: 24 months</w:t></w:r></w:p></w:body></w:document>')
    else:
        content = b"BT /F1 12 Tf 72 720 Td (Warranty: 24 months) Tj ET"
        objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream"]
        pdf, offsets = b"%PDF-1.4\n", [0]
        for index, obj in enumerate(objects, 1):
            offsets.append(len(pdf))
            pdf += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
        start = len(pdf)
        pdf += b"xref\n0 6\n0000000000 65535 f \n"
        pdf += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:])
        pdf += f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
        path.write_bytes(pdf)
    pages = rag.extract(path, extension)
    assert "24 months" in "\n".join(text for text, _ in pages)
    assert rag.chunks(pages)
