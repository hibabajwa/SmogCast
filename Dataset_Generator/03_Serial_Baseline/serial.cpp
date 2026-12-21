
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

// ==========================================
// SMOGCAST - SERIAL PM2.5 BASELINE
// ==========================================

// Simulation configuration
const int HOURS = 48;
const int STEPS_PER_HOUR = 25;
const int TOTAL_STEPS = HOURS * STEPS_PER_HOUR;

const double DX = 1000.0;
const double DIFFUSION_K = 50.0;

// PROVISIONAL: Decay coefficient not specified.
const double DECAY_LAMBDA = 0.0;

const string DATA_DIR = "../SmogCast_Dataset";

// ==========================================
// DATA STRUCTURES
// ==========================================

struct Forcing {
    double emission = 0.0;
    double u = 0.0;
    double v = 0.0;
};

using Grid = vector<vector<double>>;
using ForcingGrid = vector<vector<Forcing>>;

// ==========================================
// READ INITIAL CONDITIONS
// ==========================================

Grid readInitialGrid(int &rows, int &cols) {

    ifstream file(DATA_DIR + "/initial_conditions.csv");

    if (!file.is_open()) {
        throw runtime_error("Cannot open initial_conditions.csv");
    }

    string line;
    getline(file, line); // Skip header

    struct InitialRecord {
        int row, col;
        double pm25;
    };

    vector<InitialRecord> records;

    rows = 0;
    cols = 0;

    while (getline(file, line)) {

        if (line.empty()) continue;

        stringstream ss(line);
        string value;

        InitialRecord record;

        getline(ss, value, ',');
        record.row = stoi(value);

        getline(ss, value, ',');
        record.col = stoi(value);

        getline(ss, value, ',');
        record.pm25 = stod(value);

        if (!isfinite(record.pm25) || record.pm25 < 0.0) {
            throw runtime_error("Invalid initial PM2.5 value");
        }

        if (record.row < 0 || record.col < 0) {
            throw runtime_error("Negative grid coordinate");
        }

        records.push_back(record);

        rows = max(rows, record.row + 1);
        cols = max(cols, record.col + 1);
    }

    if (rows == 0 || cols == 0) {
        throw runtime_error("Initial dataset is empty");
    }

    Grid grid(rows, vector<double>(cols, 0.0));

    vector<vector<bool>> seen(
        rows, vector<bool>(cols, false)
    );

    for (const auto &record : records) {

        int r = record.row;
        int c = record.col;

        if (r >= rows || c >= cols) {
            throw runtime_error("Initial coordinate out of range");
        }

        if (seen[r][c]) {
            throw runtime_error("Duplicate initial grid cell");
        }

        grid[r][c] = record.pm25;
        seen[r][c] = true;
    }

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {

            if (!seen[r][c]) {
                throw runtime_error("Missing initial grid cell");
            }
        }
    }

    return grid;
}

// ==========================================
// READ HOURLY FORCING
// ==========================================

vector<ForcingGrid> readForcing(int rows, int cols) {

    ifstream file(DATA_DIR + "/hourly_forcing.csv");

    if (!file.is_open()) {
        throw runtime_error("Cannot open hourly_forcing.csv");
    }

    vector<ForcingGrid> forcing(
        HOURS,
        ForcingGrid(rows, vector<Forcing>(cols))
    );

    vector<vector<vector<bool>>> seen(
        HOURS,
        vector<vector<bool>>(
            rows, vector<bool>(cols, false)
        )
    );

    string line;
    getline(file, line); // Skip header

    int recordsRead = 0;

    while (getline(file, line)) {

        if (line.empty()) continue;

        stringstream ss(line);
        string value;

        int hour, r, c;

        Forcing f;
        double temperature, humidity;

        getline(ss, value, ',');
        hour = stoi(value);

        getline(ss, value, ',');
        r = stoi(value);

        getline(ss, value, ',');
        c = stoi(value);

        getline(ss, value, ',');
        f.emission = stod(value);

        getline(ss, value, ',');
        f.u = stod(value);

        getline(ss, value, ',');
        f.v = stod(value);

        getline(ss, value, ',');
        temperature = stod(value);

        getline(ss, value, ',');
        humidity = stod(value);

        if (hour < 0 || hour >= HOURS ||
            r < 0 || r >= rows ||
            c < 0 || c >= cols) {
            throw runtime_error("Invalid forcing coordinates");
        }

        if (!isfinite(f.emission) ||
            !isfinite(f.u) ||
            !isfinite(f.v) ||
            !isfinite(temperature) ||
            !isfinite(humidity)) {
            throw runtime_error("Invalid environmental input");
        }

        if (seen[hour][r][c]) {
            throw runtime_error("Duplicate hourly forcing cell");
        }

        forcing[hour][r][c] = f;
        seen[hour][r][c] = true;

        recordsRead++;
    }

    for (int h = 0; h < HOURS; h++) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {

                if (!seen[h][r][c]) {
                    throw runtime_error("Missing hourly forcing cell");
                }
            }
        }
    }

    cout << "Forcing records loaded: "
         << recordsRead << "\n";

    return forcing;
}

// ==========================================
// BOUNDARY HANDLING
// ==========================================

// PROVISIONAL ASSUMPTION:
// Clamping implements zero-gradient boundaries.
// Eastern crop-burning inflow is not separately
// represented in the supplied forcing dataset.

double cellValue(const Grid &grid, int r, int c) {

    int rows = static_cast<int>(grid.size());
    int cols = static_cast<int>(grid[0].size());

    r = max(0, min(r, rows - 1));
    c = max(0, min(c, cols - 1));

    return grid[r][c];
}

// ==========================================
// SERIAL GRID UPDATE
// ==========================================

void updateGrid(
    const Grid &current,
    Grid &next,
    const ForcingGrid &hourlyInput,
    double dt
) {

    int rows = static_cast<int>(current.size());
    int cols = static_cast<int>(current[0].size());

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {

            double center = current[i][j];

            double north = cellValue(current, i - 1, j);
            double south = cellValue(current, i + 1, j);
            double west  = cellValue(current, i, j - 1);
            double east  = cellValue(current, i, j + 1);

            const Forcing &f = hourlyInput[i][j];

            // 1. Diffusion: Five-point stencil

            double diffusion =
                DIFFUSION_K *
                (north + south + west + east - 4.0 * center)
                / (DX * DX);

            // 2. Advection: First-order upwind

            double dCdx;
            double dCdy;

            if (f.u >= 0.0) {
                dCdx = (center - west) / DX;
            } else {
                dCdx = (east - center) / DX;
            }

            if (f.v >= 0.0) {
                dCdy = (center - north) / DX;
            } else {
                dCdy = (south - center) / DX;
            }

            double advection =
                -(f.u * dCdx + f.v * dCdy);

            // 3. Emissions: convert hourly to per-second

            double source = f.emission / 3600.0;

            // 4. Decay

            double decay = DECAY_LAMBDA * center;

            // 5. Update concentration

            next[i][j] = center + dt *
                (diffusion + advection - decay + source);

            // Prevent negative concentrations

            next[i][j] = max(0.0, next[i][j]);
        }
    }
}

// ==========================================
// SAVE OUTPUT
// ==========================================

void saveOutput(const Grid &grid) {

    ofstream file("serial_output.csv");

    if (!file.is_open()) {
        throw runtime_error("Cannot create serial_output.csv");
    }

    file << "row,col,pm25_ug_m3\n";
    file << fixed << setprecision(6);

    for (int i = 0; i < static_cast<int>(grid.size()); i++) {
        for (int j = 0; j < static_cast<int>(grid[0].size()); j++) {

            file << i << ","
                 << j << ","
                 << grid[i][j] << "\n";
        }
    }

    file.close();
}

// ==========================================
// MAIN PROGRAM
// ==========================================

int main() {

    try {

        cout << "=================================\n";
        cout << "    SMOGCAST SERIAL BASELINE\n";
        cout << "=================================\n";

        int rows, cols;

        // Load initial conditions

        Grid current = readInitialGrid(rows, cols);

        // Separate grid for updated values

        Grid next(rows, vector<double>(cols, 0.0));

        // Load hourly environmental inputs

        auto forcing = readForcing(rows, cols);

        // Time step

        const double dt = 3600.0 / STEPS_PER_HOUR;

        cout << "\nSimulation configuration\n";
        cout << "Grid: " << rows << " x " << cols << "\n";
        cout << "Forecast duration: " << HOURS << " hours\n";
        cout << "Total time steps: " << TOTAL_STEPS << "\n";
        cout << "Time step: " << dt << " seconds\n";
        cout << "Grid spacing: " << DX << " metres\n";

        cout << "\nStarting simulation...\n\n";

        // Serial time-stepping loop

        for (int step = 0; step < TOTAL_STEPS; step++) {

            int hour = step / STEPS_PER_HOUR;

            updateGrid(
                current,
                next,
                forcing[hour],
                dt
            );

            // Swap only after all cells are updated

            current.swap(next);

            if ((step + 1) % STEPS_PER_HOUR == 0) {

                cout << "Completed hour "
                     << (step + 1) / STEPS_PER_HOUR
                     << " / " << HOURS << "\n";
            }
        }

        // Save final results

        saveOutput(current);

        // Calculate summary statistics

        double sum = 0.0;
        double maximum = 0.0;
        double minimum = current[0][0];

        for (const auto &row : current) {
            for (double value : row) {

                sum += value;
                maximum = max(maximum, value);
                minimum = min(minimum, value);
            }
        }

        double mean = sum / (rows * cols);

        cout << "\n=================================\n";
        cout << "SIMULATION COMPLETED\n";
        cout << "=================================\n";

        cout << fixed << setprecision(3);

        cout << "Mean PM2.5: " << mean << " ug/m3\n";
        cout << "Maximum PM2.5: " << maximum << " ug/m3\n";
        cout << "Minimum PM2.5: " << minimum << " ug/m3\n";

        cout << "\nOutput saved to serial_output.csv\n";

        cout << "\nNOTE: Decay and eastern-boundary\n";
        cout << "inflow remain provisional pending\n";
        cout << "confirmation of missing parameters.\n";
    }

    catch (const exception &e) {

        cerr << "\nERROR: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
