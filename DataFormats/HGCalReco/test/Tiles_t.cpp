#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>

#include "DataFormats/HGCalReco/interface/TilesHost.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"

#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

using namespace ticl;
using Acc1D = alpaka_serial_sync::Acc1D;
using Queue = alpaka_serial_sync::Queue;

namespace {

  struct Points {
    std::vector<float> etas;
    std::vector<float> phis;
    std::vector<uint32_t> ids;

    void add(float eta, float phi) {
      ids.push_back(etas.size());
      etas.push_back(eta);
      phis.push_back(phi);
    }
  };

  template <typename T>
  auto makeTile(Points const& points) {
    Queue queue(cms::alpakatools::host());
    LayerTiles<T, alpaka::DevCpu> tile(points.etas.size());
    tile.template fill<Acc1D>(queue, points.etas, points.phis, points.ids);
    return tile;
  }

  template <typename T>
  std::size_t countEntries(LayerTilesView<T> const& tile, std::array<int, 4> const& limits) {
    std::size_t entries = 0;
    for (int eta = limits[0]; eta <= limits[1]; ++eta)
      for (int phi = limits[2]; phi <= limits[3]; ++phi)
        entries += tile[tile.globalBin(eta, phi % T::nPhiBins)].size();
    return entries;
  }

  // points spread over (and beyond) the whole acceptance, in an order unrelated to the one of the bins
  template <typename T>
  Points makePoints(unsigned int n) {
    Points points;
    for (unsigned int i = 0; i < n; ++i) {
      const float x = (i * 37 % 101) / 100.f;
      const float y = (i * 53 % 97) / 97.f;
      points.add(T::minEta - 0.1f + x * (T::maxEta - T::minEta + 0.2f), (2.f * y - 1.f) * std::numbers::pi_v<float>);
    }
    return points;
  }

}  // namespace

TEMPLATE_TEST_CASE("Check the content of the bins", "[Tiles]", TileConstants, TileConstantsHFNose, TileConstantsBarrel) {
  // fewer points than bins, more points than bins, and no points at all
  const unsigned int n = GENERATE(0u, 1u, 50u, 10000u);
  const auto points = makePoints<TestType>(n);
  const auto tile = makeTile<TestType>(points);
  const auto view = tile.view();

  std::vector<std::vector<uint32_t>> expected(TestType::nBins);
  for (auto id : points.ids)
    expected[view.globalBin(points.etas[id], points.phis[id])].push_back(id);

  REQUIRE(static_cast<unsigned int>(view.size()) == n);
  for (int bin = 0; bin < TestType::nBins; ++bin) {
    const auto content = view[bin];
    // the serial backend preserves the insertion order
    REQUIRE(std::ranges::equal(content, expected[bin]));
    REQUIRE(view.count(bin) == expected[bin].size());
    REQUIRE(view.contains(bin) == not expected[bin].empty());
  }
}

TEST_CASE("Check that the layers are independent", "[Tiles]") {
  // the second layer is empty
  const std::array<unsigned int, 2> sizes{{20u, 0u}};
  TICLTracksterLinkingTilesHost tiles(sizes);
  const auto points = makePoints<TileConstants>(sizes[0]);
  const Points empty;

  Queue queue(cms::alpakatools::host());
  tiles[0].fill<Acc1D>(queue, points.etas, points.phis, points.ids);
  tiles[1].fill<Acc1D>(queue, empty.etas, empty.phis, empty.ids);

  REQUIRE(tiles.extents() == std::array<uint32_t, 2>{{20u, 0u}});
  const std::array<int, 4> all{{0, TileConstants::nEtaBins - 1, 0, TileConstants::nPhiBins - 1}};
  REQUIRE(countEntries(tiles[0].view(), all) == 20);
  REQUIRE(countEntries(tiles[1].view(), all) == 0);
}

TEMPLATE_TEST_CASE("Check the range of the bins", "[Tiles]", TileConstants, TileConstantsHFNose, TileConstantsBarrel) {
  const auto tile = makeTile<TestType>({});
  const auto view = tile.view();

  constexpr float pi = std::numbers::pi_v<float>;
  constexpr float inf = std::numeric_limits<float>::infinity();
  for (float phi : {-pi, std::nextafter(-pi, 0.f), std::nextafter(-pi, -inf), 0.f, std::nextafter(pi, 0.f), pi, 3 * pi}) {
    REQUIRE(view.phiBin(phi) >= 0);
    REQUIRE(view.phiBin(phi) < TestType::nPhiBins);
  }
  for (float eta : {-10.f, TestType::minEta, 0.f, TestType::maxEta, 10.f}) {
    REQUIRE(view.etaBin(eta) >= 0);
    REQUIRE(view.etaBin(eta) < TestType::nEtaBins);
  }
}

TEST_CASE("Check the search box and the phi wrapping", "[Tiles]") {
  constexpr auto phi_bin_width = 2. * M_PI / TileConstants::nPhiBins;
  constexpr auto phi_left = M_PI - phi_bin_width / 2.;
  constexpr auto phi_right = M_PI + phi_bin_width / 2.;
  constexpr auto phi_right2 = -M_PI + 3. * phi_bin_width / 2.;
  constexpr auto phi_right3 = M_PI + 3. * phi_bin_width / 2.;
  constexpr unsigned int entries_left = 11;
  constexpr unsigned int entries_right = 7;
  constexpr float eta = 2.0f;
  constexpr float eta_neg = -2.4f;

  Points points, points2, points_neg;
  for (unsigned int i = 0; i < entries_left; ++i) {
    points.add(eta, phi_left);
    points2.add(eta, phi_left);
    points_neg.add(eta_neg, phi_left);
  }
  for (unsigned int i = 0; i < entries_right; ++i) {
    points.add(eta, phi_right);
    points2.add(eta, phi_right2);
    points_neg.add(eta_neg, phi_right);
  }
  const auto tile = makeTile<TileConstants>(points);
  const auto tile2 = makeTile<TileConstants>(points2);
  const auto tile_neg = makeTile<TileConstants>(points_neg);
  const auto t = tile.view();
  const auto t2 = tile2.view();
  const auto t_neg = tile_neg.view();

  auto checkFull = [&](auto const& view, std::array<int, 4> const& limits) {
    REQUIRE(limits[0] <= limits[1]);
    REQUIRE(limits[2] <= limits[3]);
    REQUIRE(countEntries(view, limits) == entries_left + entries_right);
  };
  auto checkInvalid = [&](auto const& view, std::array<int, 4> const& limits) {
    REQUIRE(limits == std::array<int, 4>{{0, 0, 0, 0}});
    REQUIRE(countEntries(view, limits) == 0);
  };

  SECTION("Phi bins from positive and negative pi") { REQUIRE(t.phiBin(phi_right2) == t.phiBin(phi_right3)); }
  SECTION("Symmetric case around pi") { checkFull(t, t.searchBox(1.95, 2.05, phi_left, phi_right)); }
  SECTION("Asymmetric case around pi, negative") { checkFull(t2, t2.searchBox(1.95, 2.05, phi_left, phi_right2)); }
  SECTION("Asymmetric case around pi, positive") { checkFull(t2, t2.searchBox(1.95, 2.05, phi_left, phi_right3)); }
  SECTION("Negative eta range") { checkFull(t_neg, t_neg.searchBox(-2.45, -2.35, phi_left, phi_right2)); }
  SECTION("Overflowing eta range") { checkFull(t, t.searchBox(0., 5., phi_left, phi_right2)); }
  SECTION("Wrong mixed signs (neg,pos)") { checkInvalid(t, t.searchBox(-2.05, 1.95, phi_left, phi_right2)); }
  SECTION("Wrong mixed signs (pos,neg)") { checkInvalid(t, t.searchBox(2.05, -1.95, phi_left, phi_right2)); }
  SECTION("Wrong order, positive eta") { checkInvalid(t, t.searchBox(2.05, 1.95, phi_left, phi_right2)); }
  SECTION("Wrong order, negative eta") { checkInvalid(t, t.searchBox(-1.95, -2.05, phi_left, phi_right2)); }
}
