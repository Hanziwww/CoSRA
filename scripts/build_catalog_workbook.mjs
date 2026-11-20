import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const outputDir = path.join(projectRoot, "outputs", "workbooks");
const cellTypesPath = path.join(projectRoot, "catalog", "cell_types.csv");
const markersPath = path.join(projectRoot, "catalog", "marker_evidence.csv");
const versionPath = path.join(projectRoot, "catalog", "VERSION");
const outputPath = path.join(outputDir, "cosra_v1_cell_type_catalog.xlsx");

const [cellTypesCsv, markersCsv, versionText] = await Promise.all([
  fs.readFile(cellTypesPath, "utf8"),
  fs.readFile(markersPath, "utf8"),
  fs.readFile(versionPath, "utf8"),
]);
const sha256 = (text) => crypto.createHash("sha256").update(text, "utf8").digest("hex");
const catalogVersion = versionText.trim();

const workbook = await Workbook.fromCSV(cellTypesCsv, { sheetName: "Cell Types" });
const markerImport = await Workbook.fromCSV(markersCsv, { sheetName: "Marker Evidence" });
const markerValues = markerImport.worksheets.getItem("Marker Evidence").getRange("A1:J117").values;
const cellTypes = workbook.worksheets.getItem("Cell Types");
const markers = workbook.worksheets.add("Marker Evidence");
markers.getRange("A1:J117").values = markerValues;
const readme = workbook.worksheets.add("README");

const teal = "#0F5F5B";
const tealLight = "#D9EEEB";
const navy = "#153A5B";
const paleBlue = "#E8F0F7";
const paleGray = "#F3F5F7";
const border = "#C8D1D8";
const white = "#FFFFFF";
const text = "#172B35";

readme.showGridLines = false;
readme.getRange("A1:F1").merge();
readme.getRange("A1").values = [["CoSRA v1 Cell-Type Catalog"]];
readme.getRange("A1:F1").format = {
  fill: teal,
  font: { bold: true, color: white, size: 18 },
  rowHeight: 32,
  verticalAlignment: "center",
};
readme.getRange("A3:F3").merge();
readme.getRange("A3").values = [[
  "Read-only review workbook generated from the authoritative CSV catalog. Do not edit this XLSX as a source of truth."
]];
readme.getRange("A3:F3").format = {
  fill: tealLight,
  font: { color: text },
  wrapText: true,
  rowHeight: 34,
  verticalAlignment: "center",
};

readme.getRange("A5:B5").merge();
readme.getRange("A5").values = [["Catalog summary"]];
readme.getRange("D5:E5").merge();
readme.getRange("D5").values = [["Marker-evidence summary"]];
for (const address of ["A5:B5", "D5:E5"]) {
  readme.getRange(address).format = {
    fill: navy,
    font: { bold: true, color: white },
    verticalAlignment: "center",
  };
}
readme.getRange("A6:A9").values = [["Catalog version"], ["Cell types"], ["Active labels"], ["Provisional labels"]];
readme.getRange("B6").values = [[catalogVersion]];
readme.getRange("B7:B9").formulas = [
  ["=COUNTA('Cell Types'!A2:A51)"],
  ["=COUNTIF('Cell Types'!L2:L51,\"active\")"],
  ["=COUNTIF('Cell Types'!L2:L51,\"provisional\")"],
];
readme.getRange("D6:D9").values = [["Evidence rows"], ["Positive markers"], ["Negative markers"], ["Machine gene key"]];
readme.getRange("E6:E8").formulas = [
  ["=COUNTA('Marker Evidence'!A2:A117)"],
  ["=COUNTIF('Marker Evidence'!D2:D117,\"positive\")"],
  ["=COUNTIF('Marker Evidence'!D2:D117,\"negative\")"],
];
readme.getRange("E9").values = [["Ensembl gene ID"]];
readme.getRange("A6:B9").format.borders = { preset: "inside", style: "thin", color: border };
readme.getRange("D6:E9").format.borders = { preset: "inside", style: "thin", color: border };
readme.getRange("A6:A9").format.fill = paleGray;
readme.getRange("D6:D9").format.fill = paleGray;
readme.getRange("B7:B9").format.numberFormat = "#,##0";
readme.getRange("E6:E8").format.numberFormat = "#,##0";

readme.getRange("A11:C11").values = [["Authoritative source", "Project-relative path", "SHA256"]];
readme.getRange("A12:C13").values = [
  ["Cell-type hierarchy", "catalog/cell_types.csv", sha256(cellTypesCsv)],
  ["Marker evidence", "catalog/marker_evidence.csv", sha256(markersCsv)],
];
readme.getRange("A11:C11").format = { fill: navy, font: { bold: true, color: white } };
readme.getRange("A12:C13").format.borders = { preset: "inside", style: "thin", color: border };
readme.getRange("C12:C13").format.font = { name: "Consolas", size: 9, color: text };

readme.getRange("A15:B15").values = [["Governance rule", "Value"]];
readme.getRange("A16:B20").values = [
  ["Authority", "CSV files are authoritative; this workbook is regenerated and never read back into the pipeline."],
  ["Gene identity", "Ensembl gene ID is the machine key; gene symbol is display-only and duplicate symbols are not merged."],
  ["Closed vocabulary", "Automated annotation can select active catalog labels only."],
  ["Provisional labels", "Require explicit review before activation or use as final labels."],
  ["Provenance", "Each marker row carries species, age context, evidence tier, source URL, and an applicability note."],
];
readme.getRange("A15:B15").format = { fill: navy, font: { bold: true, color: white } };
readme.getRange("A16:A20").format.fill = paleGray;
readme.getRange("A16:B20").format.wrapText = true;
readme.getRange("A16:B20").format.borders = { preset: "inside", style: "thin", color: border };
readme.getRange("A16:B20").format.rowHeight = 34;
readme.getRange("A1:F20").format.font.name = "Aptos";
readme.getRange("A1:F20").format.verticalAlignment = "center";
readme.getRange("A:A").format.columnWidth = 24;
readme.getRange("B:B").format.columnWidth = 58;
readme.getRange("C:C").format.columnWidth = 70;
readme.getRange("D:D").format.columnWidth = 24;
readme.getRange("E:E").format.columnWidth = 22;
readme.getRange("F:F").format.columnWidth = 4;
readme.freezePanes.freezeRows(1);

function styleDataSheet(sheet, usedRange, tableName, widths, wrapColumns) {
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(1);
  sheet.getRange(usedRange).format.font = { name: "Aptos", size: 9, color: text };
  const header = usedRange.split(":")[0].replace(/[0-9]/g, "") + "1:" + usedRange.split(":")[1].replace(/[0-9]/g, "") + "1";
  sheet.getRange(header).format = {
    fill: teal,
    font: { name: "Aptos", size: 9, bold: true, color: white },
    wrapText: true,
    rowHeight: 30,
    verticalAlignment: "center",
  };
  const table = sheet.tables.add(usedRange, true, tableName);
  table.style = "TableStyleMedium2";
  table.showFilterButton = true;
  table.showBandedRows = true;
  for (const [column, width] of Object.entries(widths)) {
    sheet.getRange(`${column}:${column}`).format.columnWidth = width;
  }
  for (const column of wrapColumns) {
    sheet.getRange(`${column}2:${column}${usedRange.match(/\d+$/)[0]}`).format.wrapText = true;
  }
  sheet.getRange(usedRange).format.verticalAlignment = "top";
}

styleDataSheet(
  cellTypes,
  "A1:M51",
  "CosraCellTypes",
  { A: 16, B: 18, C: 24, D: 28, E: 26, F: 22, G: 17, H: 15, I: 26, J: 15, K: 32, L: 14, M: 44 },
  ["C", "D", "E", "F", "I", "K", "M"],
);
cellTypes.getRange("A2:A51").format.font = { name: "Consolas", size: 9, color: navy };
cellTypes.getRange("J2:J51").format.font = { name: "Consolas", size: 9, color: text };
cellTypes.getRange("L2:L51").conditionalFormats.add("containsText", {
  text: "active",
  format: { fill: "#E0F1E7", font: { color: "#1F6A3E" } },
});
cellTypes.getRange("L2:L51").conditionalFormats.add("containsText", {
  text: "provisional",
  format: { fill: "#FFF0D5", font: { color: "#8A5712" } },
});

styleDataSheet(
  markers,
  "A1:J117",
  "CosraMarkerEvidence",
  { A: 16, B: 23, C: 15, D: 13, E: 16, F: 17, G: 28, H: 18, I: 54, J: 48 },
  ["G", "I", "J"],
);
markers.getRange("A2:B117").format.font = { name: "Consolas", size: 9, color: navy };
markers.getRange("D2:D117").conditionalFormats.add("containsText", {
  text: "positive",
  format: { fill: "#E0F1E7", font: { color: "#1F6A3E" } },
});
markers.getRange("D2:D117").conditionalFormats.add("containsText", {
  text: "negative",
  format: { fill: "#FBE4E4", font: { color: "#8A2727" } },
});

await fs.mkdir(outputDir, { recursive: true });
const file = await SpreadsheetFile.exportXlsx(workbook);
await file.save(outputPath);
console.log(outputPath);
